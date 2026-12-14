"""JIT kernel caches (FA4's CuTe DSL, Triton) anchored on a persistent volume, the CuTe DSL warning filter, and the
Liger implementations pinned because of the CuTe DSL calling convention the toolkit turns on."""

from __future__ import annotations

import importlib
import logging
import os
import tempfile
import warnings

logger = logging.getLogger(__name__)

# The modules each flash backend's kernels import from, in transformers' dispatch order: FA3 runs
# through flash_attn_interface first, so a coexisting flash_attn_3 build never answers for it.
FLASH_KERNEL_MODULES = {
    "flash_attention_2": ("flash_attn",),
    "flash_attention_3": ("flash_attn_interface", "flash_attn_3"),
    "flash_attention_4": ("flash_attn.cute",),
}
# transformers' switch for its flash kernels' ``deterministic`` argument; ``full_determinism`` sets it.
FLASH_ATTENTION_DETERMINISTIC_ENV = "FLASH_ATTENTION_DETERMINISTIC"

# Liger's CuTe DSL RoPE, auto-selected at production shapes, caches one TMA handle per shape and swaps its data pointer
# per call; under CUTE_DSL_ENABLE_TVM_FFI the launch passes the tensor the handle was built from, so from the second
# same-shape launch at the latest, backward included, it rotates a stale buffer.
_PINNED_LIGER_IMPLS = {"rope": "nvidia-triton"}


def silence_cute_dsl_deprecations() -> None:
    """Each FA4 compile re-emits the ``DeprecationWarning`` under a fresh warning registry."""
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"cutlass(\.|$)")


def _accepts_writes(path: str) -> bool:
    path = os.path.abspath(path)
    while not os.path.lexists(path):
        path = os.path.dirname(path)
    return os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK)


def anchor_jit_cache_dir(var: str, subdir: str) -> None:
    """Point ``var`` at ``HF_HOME/subdir`` (else the temp dir) unless set; defaults die with a ``--rm`` container."""
    if os.environ.get(var, "").strip():
        return
    # A blank value, as an ``--env-file`` line exports it, would otherwise read as the cwd.
    os.environ.pop(var, None)
    hf_home = os.environ.get("HF_HOME")
    anchor = os.path.join(hf_home, subdir) if hf_home else None
    if anchor is not None and _accepts_writes(anchor):
        os.environ[var] = anchor
        return
    try:
        fallback = os.path.join(tempfile.gettempdir(), subdir)
    except FileNotFoundError:  # no usable temp dir at all
        fallback = None
    if fallback is not None and _accepts_writes(fallback):
        if anchor is not None:
            logger.warning("%s is not writable, so %s falls back to %s.", anchor, var, fallback)
        os.environ[var] = fallback
        return
    tried = [anchor] if anchor is not None else []
    tried.append(fallback if fallback is not None else "no usable temp dir")
    logger.warning(
        "No writable location for %s (tried %s), so it is left to the library default.", var, ", ".join(tried)
    )


def pin_liger_impls() -> None:
    """Through ``LIGER_KERNEL_IMPL_<OP>``, read ahead of every global setting. A value naming that implementation is
    kept; any other, in that variable or its legacy ``LIGER_KERNEL_BACKEND_<OP>`` spelling, raises."""
    for op, impl in _PINNED_LIGER_IMPLS.items():
        accepted = (impl, impl.split("-", 1)[1])
        pinned_var = f"LIGER_KERNEL_IMPL_{op.upper()}"
        for var in (pinned_var, f"LIGER_KERNEL_BACKEND_{op.upper()}"):
            chosen = os.environ.get(var)
            if chosen and chosen not in accepted:
                raise ValueError(
                    f"{var}={chosen} selects a Liger {op} implementation the toolkit does not run: it pins {op} "
                    f"to {impl}, since the CuTe DSL RoPE returns wrong results under CUTE_DSL_ENABLE_TVM_FFI. "
                    f"Unset {var}."
                )
        if not os.environ.get(pinned_var):
            os.environ[pinned_var] = impl


def ensure_fa4_kernel_cache_env() -> None:
    """Must run before the first ``import flash_attn.cute``, which reads the environment. Idempotent."""
    silence_cute_dsl_deprecations()
    os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")
    pin_liger_impls()
    anchor_jit_cache_dir("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "flash_attn_cute_dsl_cache")


def resolve_flash_kernel_entry(attn_impl: str, *, varlen: bool = True):
    """Resolve ``flash_attn_varlen_func`` or ``flash_attn_func`` for ``attn_impl`` across :data:`FLASH_KERNEL_MODULES`."""
    name = "flash_attn_varlen_func" if varlen else "flash_attn_func"
    for module_name in FLASH_KERNEL_MODULES[attn_impl]:
        try:
            kernel = getattr(importlib.import_module(module_name), name, None)
        except ImportError:
            continue
        if kernel is not None:
            return kernel
    raise ImportError(f"no installed {attn_impl} build provides {name}")


def flash_attention_deterministic() -> bool:
    """By transformers' own read of the variable: only ``"1"`` turns it on."""
    return os.environ.get(FLASH_ATTENTION_DETERMINISTIC_ENV, "0") == "1"


def enable_flash_attention_deterministic() -> None:
    os.environ[FLASH_ATTENTION_DETERMINISTIC_ENV] = "1"
