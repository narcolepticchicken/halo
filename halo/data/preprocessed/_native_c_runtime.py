"""Process-lifetime C11 JIT compilation, Linux ``memfd_create`` loading, and zero-copy C-buffer ownership."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa


class OwnedCBuffer:
    """Reference-counted owner for a native ``malloc`` allocation exposed to PyArrow via ``pa.foreign_buffer``."""

    __slots__ = ("_free_fn", "_ptr", "size")

    def __init__(self, ptr: int, size: int, free_fn: Callable[[int], None]) -> None:
        self._ptr = ptr
        self.size = size
        self._free_fn = free_fn

    def as_arrow_buffer(self) -> pa.Buffer:
        """Wrap the owned allocation as a zero-copy PyArrow ``Buffer`` tied to this owner's lifetime."""
        if self.size == 0 or not self._ptr:
            return pa.py_buffer(b"")
        return pa.foreign_buffer(self._ptr, self.size, base=self)

    def __del__(self) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            with contextlib.suppress(Exception):
                self._free_fn(ptr)


class _CompiledUnit:
    __slots__ = ("lib", "pending")

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        self.pending: tuple[subprocess.Popen[bytes], Path] | None = None


_units: dict[str, _CompiledUnit] = {}
_arch_flags_supported = True
_compile_dirs: set[Path] = set()


def _discard_compile_dir(directory: Path) -> None:
    if directory in _compile_dirs:
        shutil.rmtree(directory, ignore_errors=True)
        _compile_dirs.discard(directory)


def _cleanup_compile_dirs() -> None:
    for directory in tuple(_compile_dirs):
        _discard_compile_dir(directory)


atexit.register(_cleanup_compile_dirs)


def native_arch_flags() -> tuple[str, ...]:
    """Return host-CPU target optimization flags, or ``()`` if disabled/unknown."""
    if not _arch_flags_supported:
        return ()
    mach = platform.machine().lower()
    if mach in {"arm64", "aarch64"}:
        return ("-mcpu=native",)
    if mach in {"x86_64", "amd64"}:
        return ("-march=native",)
    return ()


def disable_native_arch_flags() -> None:
    """Disable host-CPU target flags for the rest of the process after a compile fallback."""
    global _arch_flags_supported
    _arch_flags_supported = False


def has_c_compiler() -> bool:
    """Whether ``gcc`` or ``cc`` is available on ``PATH``."""
    return shutil.which("gcc") is not None or shutil.which("cc") is not None


def _start_compile_unit(
    name: str,
    source: str,
    opt_level: str = "-O2",
    extra_flags: tuple[str, ...] = (),
    *,
    use_native_arch: bool = True,
) -> tuple[subprocess.Popen[bytes], Path]:
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        raise RuntimeError(f"Native C11 module {name!r} requires 'gcc' or 'cc' on PATH.")
    tmpdir = Path(tempfile.mkdtemp(prefix=f"halo_c11_{name}_"))
    _compile_dirs.add(tmpdir)
    c_path = tmpdir / f"{name}.c"
    so_path = tmpdir / f"{name}.so"
    arch_flags = native_arch_flags() if use_native_arch else ()
    cmd = [
        compiler,
        opt_level,
        *arch_flags,
        "-pipe",
        "-pthread",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-shared",
        "-fPIC",
        *extra_flags,
        str(c_path),
        "-o",
        str(so_path),
    ]
    try:
        c_path.write_text(source, encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except BaseException:
        _discard_compile_dir(tmpdir)
        raise
    return proc, so_path


def _open_library(so_path: Path) -> ctypes.CDLL:
    if hasattr(os, "memfd_create"):
        so_bytes = so_path.read_bytes()
        fd = os.memfd_create("halo_c11_so")
        try:
            view = memoryview(so_bytes)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            lib = ctypes.CDLL(f"/proc/self/fd/{fd}")
        except BaseException:
            os.close(fd)
            raise
        lib._memfd = fd
    elif sys.platform == "darwin":
        # The system loader can spend tens of milliseconds validating a new image.
        # A foreign call releases the GIL while the other units finish loading.
        loader = ctypes.CDLL(None)
        loader.dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
        loader.dlopen.restype = ctypes.c_void_p
        sys.audit("ctypes.dlopen", str(so_path))
        handle = loader.dlopen(os.fsencode(so_path), os.RTLD_LOCAL | os.RTLD_NOW)
        if not handle:
            loader.dlerror.restype = ctypes.c_char_p
            reason = loader.dlerror() or b"unknown loader error"
            raise OSError(f"Could not load {so_path.name}: {reason.decode(errors='replace')}")
        lib = ctypes.CDLL(str(so_path), handle=handle)
    else:
        lib = ctypes.CDLL(str(so_path))
    return lib


def load_shared_lib(so_path: Path) -> ctypes.CDLL:
    """Use a memfd on Linux so a noexec temporary directory cannot block loading."""
    try:
        return _open_library(so_path)
    finally:
        _discard_compile_dir(so_path.parent)


def start_compiler(
    name: str, source: str, opt_level: str, extra_flags: tuple[str, ...] = ()
) -> tuple[subprocess.Popen[bytes], Path]:
    """Start a process-owned compilation using the best supported target for this launch."""
    return _start_compile_unit(name, source, opt_level, extra_flags, use_native_arch=bool(native_arch_flags()))


def reap_compiler(pending: tuple[subprocess.Popen[bytes], Path]) -> None:
    """Drain the driver and its compiler/linker children before removing their working directory."""
    proc, so_path = pending
    try:
        if proc.returncode is None:
            proc.communicate()
    finally:
        _discard_compile_dir(so_path.parent)


def finish_compiler(
    pending: tuple[subprocess.Popen[bytes], Path], opt_level: str, extra_flags: tuple[str, ...] = ()
) -> Path:
    """Reap one unit, retrying the identical source if its native target was rejected."""
    proc, path = pending
    try:
        _, err = proc.communicate()
        # Siblings already in flight can fail after the first one disabled architecture flags.
        if proc.returncode and any(a in ("-march=native", "-mcpu=native") for a in getattr(proc, "args", ())):
            disable_native_arch_flags()
            source = path.with_suffix(".c").read_text(encoding="utf-8")
            _discard_compile_dir(path.parent)
            proc, path = _start_compile_unit(path.stem, source, opt_level, extra_flags, use_native_arch=False)
            _, err = proc.communicate()
        if proc.returncode:
            raise RuntimeError(
                f"Native C11 compilation of {path.stem!r} failed (exit {proc.returncode}): {err.decode('utf-8', 'replace')}"
            )
        return path
    except BaseException:
        reap_compiler((proc, path))
        raise


def start_background_compile(
    name: str, source: str, opt_level: str = "-O2", extra_flags: tuple[str, ...] = ()
) -> None:
    """Kick off non-blocking compilation of C11 unit ``name`` if not already compiled or compiling."""
    unit = _units.get(name)
    if unit is None:
        unit = _CompiledUnit()
        _units[name] = unit
    if unit.lib is not None or unit.pending is not None or not has_c_compiler():
        return
    unit.pending = start_compiler(name, source, opt_level, extra_flags)


def ensure_compiled_lib(
    name: str,
    source: str,
    bind_fn: Callable[[ctypes.CDLL], None],
    opt_level: str = "-O2",
    extra_flags: tuple[str, ...] = (),
) -> ctypes.CDLL:
    """Finish compiling and loading unit ``name``, caching the bound ``CDLL`` for the process lifetime."""
    unit = _units.get(name)
    if unit is None:
        unit = _CompiledUnit()
        _units[name] = unit
    if unit.lib is not None:
        return unit.lib
    pending = unit.pending
    unit.pending = None
    if pending is None:
        pending = start_compiler(name, source, opt_level, extra_flags)
    lib = load_shared_lib(finish_compiler(pending, opt_level, extra_flags))
    bind_fn(lib)
    unit.lib = lib
    return lib


def abort_pending_compiles(name: str | None = None) -> None:
    """Reap unconsumed compiler processes, including each driver's children."""
    if name is not None and name not in _units:
        return
    targets = [_units[name]] if name is not None else list(_units.values())
    for unit in targets:
        pending = unit.pending
        if pending is None:
            continue
        unit.pending = None
        reap_compiler(pending)


atexit.register(abort_pending_compiles)
