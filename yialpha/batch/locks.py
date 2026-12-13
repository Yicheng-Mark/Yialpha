"""File locks for shared resources under multi-ticker concurrency.

The batch runner fans tickers out across worker threads in ONE process, so the
contention that matters is between those threads. A process-local
``threading.Lock`` (keyed by path) fully serializes them. When the optional
``filelock`` package is installed we ALSO take an OS-level lock, so two
separate processes (e.g. a batch run plus a live analysis in another terminal)
coordinate on the same backing file. OS file locks are per-process, not
per-thread, so the threading lock is always taken first to serialize threads
within this process regardless of whether ``filelock`` is available.

This module has NO dependency on the rest of ``yialpha.batch`` (or anything in
``yialpha``) so that core modules — the memory log and the OHLCV cache — can
import it at module top level without an import cycle. ``yialpha/batch/__init__``
must stay empty for the same reason.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import socket
import sys
import threading
import time
from contextlib import nullcontext
from datetime import datetime

try:
    from filelock import FileLock as _OSFileLock, Timeout as _OSLockTimeout

    _HAS_FILELOCK = True
except ImportError:  # pragma: no cover - exercised only without the extra dep
    _HAS_FILELOCK = False
    _OSFileLock = None  # type: ignore[assignment, misc]
    _OSLockTimeout = TimeoutError  # type: ignore[assignment, misc]

logger = logging.getLogger(__name__)

# One threading.Lock per lock path, shared across every FileLock instance in
# this process so all workers racing on the same backing file serialize on one
# lock object (two FileLock instances with the same path must not each get
# their own threading.Lock, or they would not exclude each other).
_process_locks: dict[str, threading.Lock] = {}
_registry_guard = threading.Lock()


def _process_lock(path: str) -> threading.Lock:
    with _registry_guard:
        lock = _process_locks.get(path)
        if lock is None:
            lock = threading.Lock()
            _process_locks[path] = lock
        return lock


class RunLockTimeoutError(TimeoutError):
    """A run lock was not obtained within ``YIALPHA_RUN_LOCK_TIMEOUT_S``.

    Raised by :class:`FileLock.__enter__` for a run lock whose wait exceeded
    the bound; the message names the ticker/date waited for, the lock path and
    the seconds waited.
    """


#: Bounds how long a run lock may be waited for, in seconds. Unset, empty or
#: ``0`` (the default) = wait as long as before. A positive value turns a wait
#: longer than it into :class:`RunLockTimeoutError`; a negative or non-numeric
#: value warns once and falls back to 0.
RUN_LOCK_TIMEOUT_ENV = "YIALPHA_RUN_LOCK_TIMEOUT_S"

#: Longest single blocking slice of a wait. The wait is polled in slices so a
#: long one can be reported (and cut short) while the holder keeps the lock;
#: each slice still returns the moment the lock is released.
_POLL_SLICE_S = 5.0

#: Seconds of waiting between two "still waiting" warnings for one lock.
_WARN_INTERVAL_S = 30.0

#: Sidecar next to the lock file (``<path>.lock``) naming who holds it.
_HOLDER_SUFFIX = ".holder"

#: Raw env values already warned about — once per process per distinct value.
_WARNED_BAD_VALUES: set[str] = set()

#: This machine's name as the holder sidecar records it.
_THIS_HOST = socket.gethostname()
_HOLDER_PID_RE = re.compile(r"\bpid=(\d+)")
_HOLDER_HOST_RE = re.compile(r"\bhost=(\S+)")


def _pid_exists(pid: int) -> bool | None:
    """Whether a process with this PID runs; ``None`` when it cannot be told."""
    if pid <= 0:
        return False
    # sys.platform rather than os.name (they agree everywhere): mypy narrows
    # only the former, and ctypes.WinDLL / ctypes.get_last_error exist on
    # Windows alone — the CI type-check runs on Linux.
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        # PROCESS_QUERY_LIMITED_INFORMATION
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if handle:
            kernel32.CloseHandle(handle)
            return True
        # ERROR_ACCESS_DENIED: the process exists, it is just not ours to open.
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def run_lock_timeout_s() -> float:
    """The bounded wait for a run lock in seconds; ``0.0`` means unbounded."""
    raw = os.environ.get(RUN_LOCK_TIMEOUT_ENV, "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        if raw not in _WARNED_BAD_VALUES:
            _WARNED_BAD_VALUES.add(raw)
            logger.warning(
                "%s=%r is not a non-negative number of seconds; waiting for a "
                "run lock stays unbounded (the default)",
                RUN_LOCK_TIMEOUT_ENV, raw,
            )
        return 0.0
    return value


class FileLock:
    """Blocking file lock shared across threads (and processes when possible).

    Blocks until acquired — the critical sections it guards (memory-log
    read-modify-write, OHLCV cache read/write) are sub-millisecond, so
    unbounded blocking is safe and is what prevents the lost-update / torn-read
    races. Always serializes threads in this process; additionally serializes
    across processes when ``filelock`` is installed. A single instance may be
    reused across calls (acquire/release are balanced by the ``with`` block).

    A *run lock* (``label="<ticker> <date>"``, see
    ``yialpha.batch.runner.serialized_run``) is held for a whole analysis, and
    its wait is no longer silent: after every 30 s of waiting a WARNING names
    the label, the lock path and — when the holder recorded itself in the
    sidecar next to the lock file — the holder. While held, the holder writes
    that sidecar and removes it on release. With ``timeout_s`` > 0 a wait
    longer than that raises :class:`RunLockTimeoutError` instead of blocking
    forever. Unlabelled and unbounded locks (the cache / memory-log ones) are
    acquired exactly as before: plain blocking calls, no sidecar, no warning.
    """

    def __init__(self, path, *, label: str | None = None, timeout_s: float = 0.0):
        self._path = str(path)
        self._label = label
        try:
            timeout = float(timeout_s)
        except (TypeError, ValueError):
            timeout = 0.0
        # NaN and negatives are not a bound.
        self._timeout_s = timeout if math.isfinite(timeout) and timeout > 0 else 0.0
        self._plock = _process_lock(self._path)
        self._oslock = _OSFileLock(self._path + ".lock") if _HAS_FILELOCK else None

    def __enter__(self):
        if self._label is None and self._timeout_s <= 0:
            # Unlabelled and unbounded: the historical acquisition, call for
            # call -- there is nothing to report and nothing to cut short.
            self._plock.acquire()
            try:
                if self._oslock is not None:
                    self._oslock.acquire()
            except BaseException:
                self._plock.release()
                raise
            return self
        start = time.monotonic()
        deadline = start + self._timeout_s if self._timeout_s > 0 else None
        # Process-local first: serializes threads (OS locks do not).
        if not self._wait(lambda slice_s: self._plock.acquire(timeout=slice_s), start, deadline):
            raise self._timed_out(start)
        try:
            if self._oslock is not None and not self._wait(self._acquire_os, start, deadline):
                raise self._timed_out(start)
        except BaseException:
            # An OS-lock failure (or the timeout) must not strand the
            # process-local lock: every later thread queuing on this path
            # would deadlock.
            self._plock.release()
            raise
        self._record_holder()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._forget_holder()
        if self._oslock is not None:
            self._oslock.release()
        self._plock.release()
        return False

    # -- internals ----------------------------------------------------------

    def _wait(self, try_acquire, start: float, deadline: float | None) -> bool:
        """Poll ``try_acquire(slice_seconds)`` until it succeeds.

        False when the lock was not obtained before ``deadline`` (``None`` =
        never). Each call blocks for at most one poll slice, so a long wait can
        be reported and cut short while the holder keeps the lock. A wait that
        ends inside the first warning interval prints nothing.
        """
        next_warn = start + _WARN_INTERVAL_S
        while True:
            now = time.monotonic()
            slice_s = _POLL_SLICE_S if deadline is None else min(_POLL_SLICE_S, deadline - now)
            if try_acquire(slice_s):
                return True
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                return False
            if self._label is not None and now >= next_warn:
                self._warn_waiting(start, now)
                next_warn = now + _WARN_INTERVAL_S

    def _acquire_os(self, slice_s: float) -> bool:
        assert self._oslock is not None
        try:
            self._oslock.acquire(timeout=slice_s)
        except _OSLockTimeout:
            return False
        return True

    def _holder_path(self) -> str:
        return self._path + _HOLDER_SUFFIX

    def _read_holder(self) -> str | None:
        """Who recorded itself as holder, or None (nobody did / unreadable)."""
        try:
            with open(self._holder_path(), encoding="utf-8", errors="replace") as fh:
                return fh.read().strip()[:300] or None
        except OSError:
            return None

    def _record_holder(self) -> None:
        """Name this process next to the lock for whoever waits (best effort)."""
        if self._label is None:
            return
        try:
            with open(self._holder_path(), "w", encoding="utf-8") as fh:
                fh.write(
                    f"pid={os.getpid()} host={socket.gethostname()} "
                    f"started={datetime.now().isoformat(timespec='seconds')} "
                    f"label={self._label}\n"
                )
        except OSError as exc:  # the lock itself is held; the sidecar is a courtesy
            logger.debug("Could not record the holder of %s: %s", self._path, exc)

    def _forget_holder(self) -> None:
        if self._label is None:
            return
        with contextlib.suppress(OSError):
            os.remove(self._holder_path())

    def _describe_holder(self) -> str:
        """Who holds the lock, with a dead holder named as such.

        A holder killed while holding the lock (the orchestrator's watchdog
        kills the whole tree, which never runs ``__exit__``) leaves its
        sidecar behind; the next waiter's warning and timeout used to cite
        that dead PID as the holder (round-18 review). Only a holder recorded
        on THIS machine can be checked — one on another host is reported as
        written.
        """
        holder = self._read_holder()
        if not holder:
            return "not recorded"
        pid_match = _HOLDER_PID_RE.search(holder)
        host_match = _HOLDER_HOST_RE.search(holder)
        if not pid_match or not host_match or host_match.group(1) != _THIS_HOST:
            return holder
        pid = int(pid_match.group(1))
        if _pid_exists(pid) is False:
            return (
                f"{holder} [stale: pid {pid} no longer runs — its process was "
                "killed while holding the lock]"
            )
        return holder

    def _warn_waiting(self, start: float, now: float) -> None:
        logger.warning(
            "still waiting for run lock %s (%s): waited %.0fs; holder: %s",
            self._label, self._path, now - start,
            self._describe_holder(),
        )

    def _timed_out(self, start: float) -> RunLockTimeoutError:
        waited = time.monotonic() - start
        return RunLockTimeoutError(
            f"run lock for {self._label or self._path} ({self._path}) was not "
            f"obtained within {self._timeout_s:g}s (waited {waited:g}s; holder: "
            f"{self._describe_holder()})"
        )


def shared_file_lock(path, enabled: bool = True):
    """Return a ``FileLock`` for ``path`` when ``enabled``, else a no-op.

    Lets callers gate locking behind a config flag without branching at every
    call site: ``with shared_file_lock(p, cfg.get("batch_memory_lock", True)):``.
    """
    return FileLock(path) if enabled else nullcontext()
