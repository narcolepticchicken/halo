"""Process-lifetime C11 JIT compilation, Linux ``memfd_create`` loading, and zero-copy C-buffer ownership."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import logging
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa

logger = logging.getLogger(__name__)


# The page reader and packer both hand these buffers to Python's free-based owner.
C_LARGE_BUFFER = r"""
#define _GNU_SOURCE
#include <stddef.h>
void *malloc(size_t);
void *calloc(size_t, size_t);
void *realloc(void *, size_t);
void free(void *);
#ifdef __linux__
int posix_memalign(void **, size_t, size_t);
#endif

static inline void *alloc_large_buffer(size_t bytes) {
#ifdef __linux__
    /* Alignment permits transparent huge pages. An explicit MADV_HUGEPAGE hint can
       force synchronous compaction even when the kernel already enables THP. */
    const size_t alignment = 2u << 20;
    void *ptr;
    if (bytes >= alignment && !posix_memalign(&ptr, alignment, bytes)) return ptr;
#endif
    return malloc(bytes);
}
"""


class OwnedCBuffer:
    """Reference-counted owner for a native ``malloc`` allocation exposed to PyArrow via ``pa.foreign_buffer``."""

    __slots__ = ("_free_fn", "_ptr", "size")

    def __init__(self, ptr: int, size: int, free_fn: Callable[[int], None]) -> None:
        self._ptr = ptr
        self.size = size
        self._free_fn = free_fn

    @property
    def address(self) -> int:
        """Borrow the pointer while this owner is alive."""
        return self._ptr

    def as_arrow_buffer(self) -> pa.Buffer:
        """Wrap the owned allocation as a zero-copy PyArrow ``Buffer`` tied to this owner's lifetime."""
        if self.size == 0 or not self._ptr:
            return pa.py_buffer(b"")
        return pa.foreign_buffer(self._ptr, self.size, base=self)

    def __del__(self) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            try:
                self._free_fn(ptr)
            except Exception:  # Avoid module lookups after interpreter teardown.
                return


def _spawn(cmd: list[str], directory: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        process_group=0,
        env={**os.environ, "TMPDIR": str(directory)},
    )


def _terminate_group(proc: subprocess.Popen[bytes]) -> None:
    # Darwin can return EPERM for a process group that just exited.
    if proc.returncode is None and proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.returncode is None:
        _terminate_group(proc)
        proc.communicate()


class ParallelCompile:
    """Link as soon as the last object is ready, while other units or the input are still loading."""

    def __init__(self, commands: list[list[str]], link: list[str], directory: Path) -> None:
        self.commands = commands
        self.link = link
        self.directory = directory
        self.returncode: int | None = None
        self.jobs: list[subprocess.Popen[bytes]] = []
        self._cancelled = False
        self._result = (b"", b"")
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=f"link-{Path(link[-1]).stem}")
        try:
            for command in commands:
                self.jobs.append(_spawn(command, directory))
            self._thread.start()
        except BaseException:
            for job in self.jobs:
                _stop(job)
            raise

    def _run(self) -> None:
        try:
            for job in self.jobs:
                self._result = job.communicate()
                if job.returncode:
                    self.returncode = job.returncode
                    return
            if self._cancelled:
                return
            linker = _spawn(self.link, self.directory)
            self.jobs.append(linker)
            if self._cancelled:
                _terminate_group(linker)
            self._result = linker.communicate()
            self.returncode = linker.returncode
        except BaseException as exc:
            self._error = exc
        finally:
            for job in self.jobs:
                _stop(job)
            if self.returncode is None:
                self.returncode = -signal.SIGKILL

    def communicate(self) -> tuple[bytes, bytes]:
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._result

    def cancel(self) -> None:
        # Only _run drains the pipes. Calling communicate concurrently loses diagnostics.
        self._cancelled = True
        for job in self.jobs:
            _terminate_group(job)
        self._thread.join()


def cancel_compile(proc: ParallelCompile | subprocess.Popen[bytes]) -> None:
    """Reap a pending compiler and its subprocesses, including all parallel object jobs."""
    if isinstance(proc, ParallelCompile):
        proc.cancel()
    else:
        _stop(proc)


class _CompiledUnit:
    __slots__ = ("lib", "pending")

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        self.pending: tuple[ParallelCompile | subprocess.Popen[bytes], Path] | None = None


_units: dict[str, _CompiledUnit] = {}


def has_c_compiler() -> bool:
    """Whether ``gcc``, ``cc``, or ``clang`` is available on ``PATH``."""
    return shutil.which("gcc") is not None or shutil.which("cc") is not None or shutil.which("clang") is not None


def native_arch_flags() -> tuple[str, ...]:
    """Tune a process-local library only for the CPU running the bake."""
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        return ("-march=native",)
    if machine in {"aarch64", "arm64"}:
        return ("-mcpu=native",)
    return ()


def start_compile_unit(
    name: str,
    source: str,
    opt_level: str = "-O2",
    extra_flags: tuple[str, ...] = (),
    *,
    parts: tuple[tuple[str, str], ...] = (),
) -> tuple[ParallelCompile | subprocess.Popen[bytes], Path]:
    """Start a compiler in a private directory that is discarded on exit."""
    compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if compiler is None:
        raise RuntimeError(f"Native C11 module {name!r} requires 'gcc' or 'cc' or 'clang' on PATH.")
    tmpdir = Path(tempfile.mkdtemp(prefix=f"halo_c11_{name}_"))
    atexit.register(shutil.rmtree, tmpdir, True)
    c_path = tmpdir / f"{name}.c"
    so_path = tmpdir / f"{name}.so"
    c_path.write_text(source, encoding="utf-8")
    cmd = [
        compiler,
        "-pipe",
        "-pthread",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-fPIC",
        *native_arch_flags(),
        *extra_flags,
    ]
    if parts:
        objects = [str(tmpdir / f"{i}.o") for i in range(len(parts))]
        commands = [
            [*cmd, opt, f"-D{define}", "-c", str(c_path), "-o", obj]
            for (define, opt), obj in zip(parts, objects, strict=True)
        ]
        link = [compiler, "-shared", "-pthread", *objects, "-o", str(so_path)]
        return ParallelCompile(commands, link, tmpdir), so_path
    return _spawn([*cmd, opt_level, "-shared", str(c_path), "-o", str(so_path)], tmpdir), so_path


def load_shared_lib(so_path: Path) -> ctypes.CDLL:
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


def finish_compile_unit(proc: ParallelCompile | subprocess.Popen[bytes], so_path: Path) -> Path:
    """Reap the compiler and retry without host tuning on rejection."""
    _, err = proc.communicate()
    if proc.returncode:
        flags = native_arch_flags()
        commands = proc.commands if isinstance(proc, ParallelCompile) else [getattr(proc, "args", ())]
        if any(flag in cmd for flag in flags for cmd in commands):
            logger.warning("Retrying %s without %s: %s", so_path.stem, flags, err.decode("utf-8", "replace"))
            retry = [[arg for arg in cmd if arg not in flags] for cmd in commands]
            proc = (
                ParallelCompile(retry, proc.link, so_path.parent)
                if isinstance(proc, ParallelCompile)
                else _spawn(retry[0], so_path.parent)
            )
            _, err = proc.communicate()
        if proc.returncode:
            shutil.rmtree(so_path.parent, ignore_errors=True)
            raise RuntimeError(
                f"Native C11 compilation of {so_path.stem!r} failed (exit {proc.returncode}): "
                f"{err.decode('utf-8', 'replace')}"
            )
    return so_path


def start_background_compile(
    name: str,
    source: str,
    opt_level: str = "-O2",
    extra_flags: tuple[str, ...] = (),
    *,
    parts: tuple[tuple[str, str], ...] = (),
) -> None:
    """Kick off non-blocking compilation of C11 unit ``name`` if not already compiled or compiling."""
    unit = _units.get(name)
    if unit is None:
        unit = _CompiledUnit()
        _units[name] = unit
    if unit.lib is not None or unit.pending is not None or not has_c_compiler():
        return
    unit.pending = start_compile_unit(name, source, opt_level=opt_level, extra_flags=extra_flags, parts=parts)


def ensure_compiled_lib(
    name: str,
    source: str,
    bind_fn: Callable[[ctypes.CDLL], None],
    opt_level: str = "-O2",
    extra_flags: tuple[str, ...] = (),
    *,
    parts: tuple[tuple[str, str], ...] = (),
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
        else start_compile_unit(name, source, opt_level=opt_level, extra_flags=extra_flags, parts=parts)
    )
    lib = load_shared_lib(finish_compile_unit(proc, so_path))
    bind_fn(lib)
    unit.lib = lib
    return lib


def abort_pending_compiles(name: str | None = None) -> None:
    """Terminate and reap any unconsumed background compiler process(es)."""
    targets = list(_units.values()) if name is None else ([_units[name]] if name in _units else [])
    for unit in targets:
        pending = unit.pending
        if pending is None:
            continue
        unit.pending = None
        cancel_compile(pending[0])
        shutil.rmtree(pending[1].parent, ignore_errors=True)


atexit.register(abort_pending_compiles)
