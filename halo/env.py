"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def qwen3_packed_offline_grpo_enabled() -> bool:
    """Whether ``OfflineGRPOTrainer`` packs ``qwen3`` batches into one varlen pass and scores active completions."""
    return env_flag("HALO_QWEN3_PACKED_OFFLINE_GRPO", True)


def qwen3_fused_qk_rope_enabled() -> bool:
    """Whether ``Qwen3Attention`` runs the fused fp32 Triton QK-RMSNorm + split-half RoPE kernel on CUDA."""
    return env_flag("HALO_QWEN3_FUSED_QK_ROPE", True)


def qwen3_fused_layers_enabled() -> bool:
    """Whether Qwen3 uses fused RMSNorm and SwiGLU on CUDA."""
    return env_flag("HALO_QWEN3_FUSED_LAYERS", True)


def qwen3_compiled_layer_enabled() -> bool:
    """Whether unpadded single-sequence Qwen3 decoder layers use ``torch.compile(..., dynamic=True)`` on CUDA."""
    return env_flag("HALO_QWEN3_COMPILED_LAYER", True)


def qwen3_compiled_decoder_enabled() -> bool:
    """Whether offline GRPO dispatches the Qwen3 decoder stack directly."""
    return env_flag("HALO_QWEN3_COMPILED_DECODER", True)


def qwen3_cuda_graph_enabled() -> bool:
    """Capture the dense or packed Qwen3 decoder and its backward on CUDA."""
    return env_flag("HALO_QWEN3_CUDA_GRAPH", True)


def qwen3_packed_cuda_graph_enabled(*, fp8: bool = False) -> bool:
    """Capture packed Qwen3 offline GRPO by default when the decoder uses explicit FP8."""
    return env_flag("HALO_QWEN3_PACKED_CUDA_GRAPH", fp8)


def qwen3_fp8_linear_enabled() -> bool:
    """Request FP8 for all four Qwen3 projections. Configuration checks the device and layout."""
    return env_flag("HALO_QWEN3_FP8_LINEAR", False)


def qwen3_packed_fp8_linear_enabled() -> bool:
    """Use Hopper SM90 rowwise FP8 on multi-sequence packed batches when HALO_QWEN3_FP8_LINEAR is unset."""
    return env_flag("HALO_QWEN3_PACKED_FP8_LINEAR", True)


def qwen3_bwd_mlp_fp8_enabled() -> bool:
    """Request partitioned FP8 products only in Qwen3 MLP backward."""
    return env_flag("HALO_QWEN3_BWD_MLP_FP8", False)


def qwen3_graph_diag_enabled() -> bool:
    """Log decoder graph usage, checkpoint relaxation and active head gradient counts."""
    return env_flag("HALO_QWEN3_GRAPH_DIAG", False)


def grpo_head_compaction_enabled() -> bool:
    """Skip active-token head backward rows with a zero incoming log-probability gradient."""
    return env_flag("HALO_GRPO_HEAD_COMPACTION", True)


def qwen3_cpp_wrapper_enabled() -> bool:
    """Whether compiled dense Qwen3 decoder layers use Inductor's C++ GPU wrapper to trim Python dispatch."""
    return env_flag("HALO_QWEN3_CPP_WRAPPER", True)


def qwen3_auto_checkpoint_relax_enabled() -> bool:
    """Whether Qwen3 relaxes layer checkpointing when CUDA free VRAM safely accommodates activations."""
    return env_flag("HALO_QWEN3_AUTO_CHECKPOINT_RELAX", True)


def qwen3_fa3_enabled() -> bool:
    """Whether Qwen3 attention and varlen kernels dispatch to Hopper FlashAttention-3 on SM90 CUDA."""
    return env_flag("HALO_QWEN3_FA3", True)


def qwen3_fa3_dense_enabled() -> bool:
    """Whether dense single-sequence compiled Qwen3 layers dispatch to FA3 instead of Inductor SDPA."""
    return env_flag("HALO_QWEN3_FA3_DENSE", False)


def qwen3_fa3_varlen_compile_enabled() -> bool:
    """Whether packed varlen Qwen3 layers dispatch through compiled pure-PyTorch FA3 layer wrapper."""
    return env_flag("HALO_QWEN3_FA3_VARLEN_COMPILE", False)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()
