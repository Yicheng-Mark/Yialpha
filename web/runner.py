"""Spawn ``scripts/run_robust.py`` as a subprocess and watch its progress.

We never call ``propagate()`` in-process: an LLM mid-response hang freezes
the interpreter (``ssl.read`` cannot be interrupted) and there is no in-process
recovery. ``run_robust`` runs each ticker in its own OS process behind a
wall-clock watchdog with ``taskkill /F /T`` so a hang is killed and retried.

We deliberately do NOT add an outer timeout or force-kill here — ``run_robust``
owns that contract, and a second outer watchdog would race it (double-kill,
spurious retries). The watcher only reads stdout for the coarse-grained
``attempt N/M`` banner and records the final exit code.

Success criterion is ``proc.returncode == 0``. ``run_robust`` internally
treats a run as successful only when a fresh ``complete_report.md`` appeared
(rc 0 with no new report → retry), so rc 0 is a reliable completion signal.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from web import store

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ROBUST = _PROJECT_ROOT / "scripts" / "run_robust.py"

# Matches run_robust's per-attempt stdout banner:
#   "[AAPL] ▶️ attempt 2/3 → log robust_AAPL_..._a2.log"
# Only this banner carries N/M; the success/retry lines carry a single number.
_ATTEMPT_RE = re.compile(r"attempt\s+(\d+)/(\d+)")

# Keep this many recent stdout lines for the (P1) log-tail view.
_LOG_TAIL_MAX = 50

# UI language code -> config output_language value. English matches the config
# default (get_language_instruction() then adds no prompt tokens). Used only to
# set YIALPHA_OUTPUT_LANGUAGE on the child env — run_robust's argv is untouched
# (byte-identical to a plain CLI run); default_config._apply_env_overrides
# applies it in the child.
_LANG_MAP = {"en": "English", "zh": "Chinese"}


# --------------------------------------------------------------------------- #
# .env refresh — a long-lived server must see the operator's later edits
# --------------------------------------------------------------------------- #

_DOTENV_PATH = _PROJECT_ROOT / ".env"


def _read_dotenv(path: Path) -> dict[str, str | None] | None:
    """``dotenv_values`` of ``path``; ``{}`` for a file that defines no key.

    ``None`` when "what the file says" is unknown — it is missing, or it is
    there and cannot be read (permission, decoding) — and the caller must
    change nothing then: treating an unknown file as empty would strip every
    key it defined at start. An existing, empty file IS ``{}``.
    """
    try:
        if not path.exists():
            return None
        values = dotenv_values(path)
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(".env at %s cannot be read (%r); the environment stays as it is", path, exc)
        return None
    return values if isinstance(values, dict) else {}


# What the project ``.env`` last gave this process's environment. It starts as
# the file's values at import — ``load_dotenv`` ran just before
# (``yialpha/__init__``) and put them into the environment for every key that
# was not already there — and every successful refresh replaces it with what
# the file says now. A variable that still carries the value the file last
# gave it came FROM the file; one that does not was exported by the operator
# (or the machine), which wins, exactly as it does for python-dotenv itself.
# Kept in place (cleared and refilled, never rebound) so the comparison is
# against the value this process applied, not the one it started with.
_START_FILE_VALUES: dict[str, str | None] = _read_dotenv(_DOTENV_PATH) or {}


def refresh_env_from_dotenv() -> int:
    """Apply the operator's later ``.env`` edits to this process's environment.

    ``load_dotenv`` runs once, at import, so a server that stays up for days
    kept spawning children with the key, provider, model names and proxy it
    had at start (round-18). For every key the CURRENT file gives a value:

    * the variable still equals its start-of-file value (or the key was not
      in the file at start and the variable is unset) and the file changed
      it → the variable follows the file;
    * anything else — an operator-exported value, a variable this process
      changed meanwhile — is left alone: the explicit environment beats
      ``.env``.

    A key the file no longer lists at all (deleted, or commented out) is
    removed the same way: when the variable still holds the value the file
    gave it. A key the file lists without a value (``export KEY``) clears
    nothing, as ``load_dotenv`` would.

    Never raises (a file that cannot be read is a warning and changes
    nothing); returns how many variables were changed.
    """
    current = _read_dotenv(_DOTENV_PATH)
    if current is None:
        return 0
    updated = 0
    for key, value in current.items():
        if value is None:
            continue  # a key without a value never clears the environment
        start = _START_FILE_VALUES.get(key)
        if os.environ.get(key) == start and value != start:
            os.environ[key] = value
            updated += 1
    for key, start in _START_FILE_VALUES.items():
        if start is None or key in current:
            continue
        if os.environ.get(key) == start:
            del os.environ[key]
            updated += 1
    _START_FILE_VALUES.clear()
    _START_FILE_VALUES.update(current)
    return updated


# --------------------------------------------------------------------------- #
# Orphaned runs — analyses started before this server process existed
# --------------------------------------------------------------------------- #

# ``yialpha.batch.runner.serialized_run`` locks each run under BOTH configured
# roots: ``<root>/.run_locks/<TICKER>-<digest>[.lock]``, the digest covering
# (ticker, date). This server never takes those locks itself (it spawns
# ``run_robust``), so a lock that cannot be acquired with a zero timeout
# belongs to a process that is not a child of this server: the one the
# previous server process started and lost at the restart, or a run started
# from a terminal (round-18). The old startup forgot it: the single slot was
# freed and the SAME ticker + date was accepted again, so two orchestrators
# ran and billed one analysis. A submit is refused only for that same run —
# its own lock name is one of the held ones; a different ticker or date was
# always free to run next to a terminal run, and still is.
_RUN_LOCK_SUBDIR = ".run_locks"
_RUN_LOCK_DIGEST_LEN = 24
_HEX_DIGITS = frozenset("0123456789abcdef")
# One probe at a time in this process: two probes testing the same lock file
# at once would read each other's few-microsecond hold as "still running".
_PROBE_LOCK = threading.Lock()


def run_lock_dirs() -> list[Path]:
    """The lock directory of ``yialpha.batch.runner.serialized_run``.

    The batch runner locks a run under both configured roots, the results
    root among them; the one under the results root this server serves is
    the one to read, spelled its way (``<root>/.run_locks``). ``store``
    resolves ``YIALPHA_RESULTS_DIR`` exactly as the child's ``results_dir``
    does. One directory is enough: a run in flight always holds this one.
    """
    return [Path(store.LOGS_ROOT).expanduser().resolve() / _RUN_LOCK_SUBDIR]


def _ticker_of_lock(stem: str) -> str | None:
    """``<TICKER>-<24 hex digits>`` → ``<TICKER>``; ``None`` when unreadable."""
    head, sep, digest = stem.rpartition("-")
    if sep and head and len(digest) == _RUN_LOCK_DIGEST_LEN and set(digest) <= _HEX_DIGITS:
        return head
    return None


def _lock_is_held(lock_file: Path) -> bool:
    """True when ``lock_file`` cannot be acquired with a zero timeout."""
    from filelock import FileLock, Timeout

    lock = FileLock(str(lock_file), timeout=0)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    except OSError as exc:
        # Vanished between listing and open, read-only, a reparse point: the
        # lock cannot be tested here, which is not evidence of a running
        # analysis.
        logger.warning("run-lock probe: %s cannot be tested (%r); treated as free", lock_file, exc)
        return False
    lock.release()
    return False


def run_lock_stem(ticker: str, date: str) -> str | None:
    """The run-lock name ``serialized_run`` takes for (ticker, date) — the
    same recipe, character for character (``tests/test_round18_web.py`` pins
    it against the real lock). ``None`` for a ticker that cannot be a file
    name; such a submit is refused by the input gates before it gets here."""
    from yialpha.dataflows.utils import safe_ticker_component

    try:
        safe = safe_ticker_component(ticker.strip().upper())
    except ValueError:
        return None
    digest = hashlib.sha256(
        json.dumps([safe, str(date)], ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    return f"{safe}-{digest}"


def probe_orphan_runs() -> dict[str, str | None]:
    """What is in flight right now: every held lock file's name, mapped to the
    ticker it names (``None`` when the name does not carry one).

    A lock file nobody holds is not an orphan: its existence proves nothing,
    only the zero-timeout acquire does. A lock directory that cannot be
    listed is a warning and reads as empty.
    """
    held: dict[str, str | None] = {}
    with _PROBE_LOCK:
        for lock_dir in run_lock_dirs():
            try:
                lock_files = sorted(lock_dir.glob("*.lock"))
            except OSError as exc:
                logger.warning(
                    "run-lock probe: cannot list %s (%r); treated as no analysis in flight",
                    lock_dir,
                    exc,
                )
                continue
            for lock_file in lock_files:
                if _lock_is_held(lock_file):
                    held[lock_file.stem] = _ticker_of_lock(lock_file.stem)
    return held


def refresh_orphan_runs() -> dict[str, str | None]:
    """Re-probe and record the result on the registry; returns what was found.

    Called at startup (before ``registry.reset()``), on every submit and on
    the status request of a task this process does not know. Synchronous and
    cheap (a directory listing and one zero-timeout acquire per lock file),
    so the HTTP handlers run it in the threadpool. A probe that fails is a
    warning and reads as "nothing in flight": it must never take the startup
    or a request down.
    """
    try:
        held = probe_orphan_runs()
    except Exception as exc:  # noqa: BLE001 -- see the docstring
        logger.warning("run-lock probe failed (%r); treated as no analysis in flight", exc)
        held = []
    registry.set_orphan_runs(held)
    return held


# run_robust's usage errors (argparse, its own --date guard) exit 2; every
# other non-zero exit is a run that failed and says why on its last line.
_USAGE_ERROR_RC = 2
_FAILURE_LINE_MAX = 200


def _last_meaningful_line(lines: list[str]) -> str:
    """The last output line that says something: not blank, not a rule or a
    banner of punctuation only. Runs of blanks collapse to one space (the
    orchestrator's summary rows are column-padded)."""
    for line in reversed(lines):
        text = " ".join(line.split())
        if text and any(ch.isalnum() for ch in text):
            return text
    return ""


def _failure_reason(rc: int | None, lines: list[str]) -> str:
    """``run_robust exited <rc>``, plus the last meaningful output line of a
    failed run (round-18).

    The reason of a crash used to live only in the per-attempt log file on
    the server's disk; the task page carried the bare exit code. The
    orchestrator's final line names it (``… exit 1 (log=…)`` / ``DEGRADED: …``
    / ``killed: wall_clock …``); it is trimmed to keep the status pill
    readable. A usage error keeps the bare code.
    """
    reason = f"run_robust exited {rc}"
    if rc == _USAGE_ERROR_RC:
        return reason
    line = _last_meaningful_line(lines)
    if not line:
        return reason
    if len(line) > _FAILURE_LINE_MAX:
        line = line[:_FAILURE_LINE_MAX] + "…"
    return f"{reason}: {line}"


@dataclass
class TaskState:
    task_id: str
    ticker: str
    date: str
    asset_type: str
    started_at: float
    language: str = "en"  # UI language code; routed to child as output_language
    status: str = "running"  # running | done | error
    attempt: int = 0
    max_attempts: int = 0
    report_dir: str | None = None  # newest <TICKER>_<stamp>/ after success
    error: str | None = None
    finished_at: float | None = None
    pid: int | None = None
    log_tail: list[str] = field(default_factory=list)


class TaskRegistry:
    """In-memory task registry. A server restart loses history (acceptable)."""

    def __init__(self) -> None:
        self.tasks: dict[str, TaskState] = {}
        self._running_id: str | None = None
        # Runs another process is still working on, as ``{lock name: ticker
        # | None}``: their batch run lock is held, so they were not started by
        # this process. Written by ``refresh_orphan_runs``; read by
        # ``POST /api/analyze`` and by the 404 of an unknown task.
        self.orphan_runs: dict[str, str | None] = {}

    def is_busy(self) -> bool:
        """True iff a task is currently in the running state.

        Single-slot concurrency: VPN single connection + LLM rpm + one form.
        """
        rid = self._running_id
        st = self.tasks.get(rid) if rid else None
        return st is not None and st.status == "running"

    def get(self, task_id: str) -> TaskState | None:
        return self.tasks.get(task_id)

    def release(self, task_id: str) -> None:
        """Release the single running slot, but only for its owning task."""
        if self._running_id == task_id:
            self._running_id = None

    def reset(self) -> None:
        """Clear all task state, releasing any stale busy slot.

        Called at server startup (lifespan) to recover from a crash/restart
        that left a task stuck in the ``running`` state. Fail-closed: we never
        reattach to or trust an orphaned ``run_robust`` subprocess from the
        previous process — its PID is lost and the slot is freed so the UI is
        usable again. The orphan writes its result to disk and exits naturally
        — and while it does, its batch run lock keeps ``POST /api/analyze``
        answering 409 (``refresh_orphan_runs`` runs right before this at
        startup and again on every submit).
        """
        self.tasks.clear()
        self._running_id = None
        self.orphan_runs = {}

    def set_orphan_runs(self, held: dict[str, str | None]) -> None:
        """Record what ``refresh_orphan_runs`` found (startup, then each probe)."""
        self.orphan_runs = dict(held)


registry = TaskRegistry()

# asyncio keeps only weak references to scheduled tasks. Retain watcher tasks
# until completion so registry cleanup cannot disappear during garbage
# collection and leave the UI permanently busy.
_WATCH_TASKS: set[asyncio.Task[None]] = set()


def _build_cmd(ticker: str, date: str, asset_type: str) -> list[str]:
    cmd = [
        sys.executable,
        str(_ROBUST),
        "--tickers",
        ticker,
        "--date",
        date,
        "--workers",
        "1",
    ]
    # asset_type == "auto" → omit --asset-type entirely so run_robust's argv
    # is byte-identical to a plain CLI run (detect_asset_type auto-resolves).
    if asset_type and asset_type != "auto":
        cmd += ["--asset-type", asset_type]
    return cmd


async def spawn(ticker: str, date: str, asset_type: str, language: str = "en") -> str:
    """Start a run_robust subprocess and register it; return the task_id.

    Caller must have already checked ``registry.is_busy()``.
    """
    # The operator's .env edits since the last spawn, so this child gets the
    # file as it is now. Synchronous on purpose: no await may sit between the
    # caller's busy check and the reservation below.
    refresh_env_from_dotenv()
    task_id = uuid.uuid4().hex
    state = TaskState(
        task_id=task_id,
        ticker=ticker,
        date=date,
        asset_type=asset_type,
        started_at=time.time(),
        language=language,
    )
    registry.tasks[task_id] = state
    registry._running_id = task_id

    # PYTHONUTF8 so the child's emoji/中文 stdout never trips GBK (cp936).
    env = {**os.environ, "PYTHONUTF8": "1"}
    # Route the UI language to the child's output_language config so the
    # already-wired get_language_instruction() localizes every agent's report.
    # Env (not argv) so run_robust's cmd stays byte-identical to a plain CLI run.
    env["YIALPHA_OUTPUT_LANGUAGE"] = _LANG_MAP.get(language, "English")
    cmd = _build_cmd(ticker, date, asset_type)
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(_PROJECT_ROOT),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except BaseException as exc:
        # The slot is reserved before the first await so two requests cannot
        # race into one process. A launch failure must therefore roll that
        # reservation back explicitly.
        state.status = "error"
        state.error = f"failed to start analysis: {exc!r}"
        state.finished_at = time.time()
        registry.release(task_id)
        raise
    state.pid = proc.pid
    # Fire-and-forget watcher; the registry is its only state.
    watcher = asyncio.create_task(_watch(proc, state))
    _WATCH_TASKS.add(watcher)
    watcher.add_done_callback(_WATCH_TASKS.discard)
    return task_id


async def _watch(proc: asyncio.subprocess.Process, state: TaskState) -> None:
    """Read stdout lines for attempt banners, then record the final exit code."""
    assert proc.stdout is not None
    rc: int | None = None
    try:
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip()
                m = _ATTEMPT_RE.search(text)
                if m:
                    state.attempt = int(m.group(1))
                    state.max_attempts = int(m.group(2))
                if len(state.log_tail) >= _LOG_TAIL_MAX:
                    state.log_tail.pop(0)
                state.log_tail.append(text)
        except Exception as exc:  # noqa: BLE001 -- still wait for child exit
            state.error = f"watch output error: {exc!r}"

        try:
            rc = await proc.wait()
        except Exception as exc:  # noqa: BLE001 -- cleanup must always run
            state.status = "error"
            state.error = f"watch wait error: {exc!r}"
    finally:
        state.finished_at = time.time()
        try:
            if rc == 0:
                state.status = "done"
                # Point at the newest complete report dir for this ticker (download).
                reports = store.list_reports(state.ticker)
                if reports:
                    state.report_dir = reports[0]["dir"]
            elif state.status != "error":
                state.status = "error"
                state.error = state.error or _failure_reason(rc, state.log_tail)
        except Exception as exc:  # noqa: BLE001 -- registry release is mandatory
            state.status = "error"
            state.error = f"post-run report lookup failed: {exc!r}"
        finally:
            registry.release(state.task_id)
