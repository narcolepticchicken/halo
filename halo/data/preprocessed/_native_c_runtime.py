"""Process-lifetime C11 JIT compilation, Linux ``memfd_create`` loading, and zero-copy C-buffer ownership."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
import platform
import shutil
import subprocess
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


PendingCompile = tuple[subprocess.Popen[bytes], Path]


class _CompiledUnit:
    __slots__ = ("lib", "pending")

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        self.pending: PendingCompile | None = None


_units: dict[str, _CompiledUnit] = {}
_build_dirs: dict[Path, tempfile.TemporaryDirectory[str]] = {}


def _find_compiler() -> str | None:
    return shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")


def has_c_compiler() -> bool:
    """Whether a C compiler is available on PATH."""
    return _find_compiler() is not None


def start_compile_unit(
    name: str, source: str, opt_level: str = "-O2", extra_flags: tuple[str, ...] = ()
) -> PendingCompile:
    """Start a C11 compiler in a private, transient build directory."""
    compiler = _find_compiler()
    if compiler is None:
        raise RuntimeError(f"Native C11 module {name!r} requires 'gcc' or 'cc' (or 'clang') on PATH.")
    # GCC and Clang support native ISA selection on x86. Other targets use portable C.
    flags = ("-march=native",) if opt_level != "-O0" and platform.machine() in {"x86_64", "AMD64"} else ()
    directory = tempfile.TemporaryDirectory(prefix=f"halo_c11_{name}_", ignore_cleanup_errors=True)
    tmpdir = Path(directory.name)
    c_path = tmpdir / f"{name}.c"
    so_path = tmpdir / f"{name}.so"
    try:
        c_path.write_text(source, encoding="utf-8")
        cmd = [
            compiler,
            "-std=c11",
            opt_level,
            *flags,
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
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "TMPDIR": str(tmpdir.resolve())},
        )
    except BaseException:
        directory.cleanup()
        raise
    _build_dirs[so_path] = directory
    return proc, so_path


def _discard_build(so_path: Path) -> None:
    directory = _build_dirs.pop(so_path, None)
    if directory is not None:
        directory.cleanup()


def abort_compile_unit(pending: PendingCompile) -> None:
    """Let the driver reap its frontend and linker before discarding an unused build."""
    proc, so_path = pending
    try:
        proc.communicate()
    finally:
        _discard_build(so_path)


def load_compiled_lib(so_path: Path) -> ctypes.CDLL:
    """Load a transient compiler output, using an anonymous memfd on noexec Linux filesystems."""
    try:
        if not hasattr(os, "memfd_create"):
            return ctypes.CDLL(str(so_path))
        view = memoryview(so_path.read_bytes())
        fd = os.memfd_create("halo_c11_so", 0)
        try:
            while view:
                view = view[os.write(fd, view) :]
            lib = ctypes.CDLL(f"/proc/self/fd/{fd}")
        except BaseException:
            os.close(fd)
            raise
        # Reusing this fd number would make dlopen return the previous module.
        lib._memfd = fd
        return lib
    finally:
        _discard_build(so_path)


def finish_compile_unit(pending: PendingCompile, bind_fn: Callable[[ctypes.CDLL], None]) -> ctypes.CDLL:
    """Consume the pending handle, raising compiler diagnostics before binding the library."""
    proc, so_path = pending
    try:
        _, err = proc.communicate()
    except BaseException:
        abort_compile_unit(pending)
        raise
    if proc.returncode != 0:
        _discard_build(so_path)
        raise RuntimeError(
            f"Native C11 compilation of {so_path.stem!r} failed (exit {proc.returncode}): {err.decode('utf-8', 'replace')}"
        )
    lib = load_compiled_lib(so_path)
    bind_fn(lib)
    return lib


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
    unit.pending = start_compile_unit(name, source, opt_level=opt_level, extra_flags=extra_flags)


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
    pending = unit.pending or start_compile_unit(name, source, opt_level, extra_flags)
    unit.pending = None
    unit.lib = finish_compile_unit(pending, bind_fn)
    return unit.lib


def abort_pending_compiles(name: str | None = None) -> None:
    """Drain any unconsumed background compilers."""
    for key, unit in list(_units.items()):
        if (name is None or name == key) and unit.pending is not None:
            pending, unit.pending = unit.pending, None
            abort_compile_unit(pending)


atexit.register(abort_pending_compiles)
