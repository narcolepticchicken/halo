"""Process-lifetime C11 JIT compilation, Linux ``memfd_create`` loading, and zero-copy C-buffer ownership."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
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


class _CompiledUnit:
    __slots__ = ("lib", "pending")

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        self.pending: tuple[subprocess.Popen[bytes], Path] | None = None


_units: dict[str, _CompiledUnit] = {}


def has_c_compiler() -> bool:
    """Whether ``gcc``, ``cc``, or ``clang`` is available on ``PATH``."""
    return shutil.which("gcc") is not None or shutil.which("cc") is not None or shutil.which("clang") is not None


def _start_compile_unit(
    name: str, source: str, opt_level: str = "-O2", extra_flags: tuple[str, ...] = ()
) -> tuple[subprocess.Popen[bytes], Path]:
    compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if compiler is None:
        raise RuntimeError(f"Native C11 module {name!r} requires 'gcc', 'cc', or 'clang' on PATH.")
    tmpdir = Path(tempfile.mkdtemp(prefix=f"halo_c11_{name}_"))
    atexit.register(shutil.rmtree, tmpdir, True)
    c_path = tmpdir / f"{name}.c"
    so_path = tmpdir / f"{name}.so"
    c_path.write_text(source, encoding="utf-8")
    cmd = [
        compiler,
        opt_level,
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
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc, so_path


def _load_shared_lib(so_path: Path) -> ctypes.CDLL:
    """Load ``so_path`` via an anonymous ``memfd`` on Linux so a ``noexec`` ``/tmp`` mount never blocks ``dlopen``."""
    if hasattr(os, "memfd_create"):
        so_bytes = so_path.read_bytes()
        fd = os.memfd_create("halo_c11_so", 0)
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
        shutil.rmtree(so_path.parent, ignore_errors=True)
        return lib
    return ctypes.CDLL(str(so_path))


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
    unit.pending = _start_compile_unit(name, source, opt_level=opt_level, extra_flags=extra_flags)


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
    proc, so_path = (
        pending
        if pending is not None
        else _start_compile_unit(name, source, opt_level=opt_level, extra_flags=extra_flags)
    )
    _out, err = proc.communicate()
    if proc.returncode != 0:
        shutil.rmtree(so_path.parent, ignore_errors=True)
        raise RuntimeError(
            f"Native C11 compilation of {name!r} failed (exit {proc.returncode}): {err.decode('utf-8', 'replace')}"
        )
    lib = _load_shared_lib(so_path)
    bind_fn(lib)
    unit.lib = lib
    return lib


def abort_pending_compiles(name: str | None = None) -> None:
    """Terminate and reap any unconsumed background compiler process(es)."""
    targets = [_units[name]] if (name is not None and name in _units) else list(_units.values())
    for unit in targets:
        pending = unit.pending
        if pending is None:
            continue
        unit.pending = None
        proc, so_path = pending
        with contextlib.suppress(OSError):
            if proc.poll() is None:
                proc.kill()
            proc.communicate()
        shutil.rmtree(so_path.parent, ignore_errors=True)


atexit.register(abort_pending_compiles)
