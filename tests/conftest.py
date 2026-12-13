"""Shared pytest fixtures that prevent CI hangs when API keys are absent."""

import builtins
import contextlib
import glob
import io
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Test markers (unit / integration) are declared in pyproject.toml's
# [tool.pytest.ini_options] alongside --strict-markers, so they don't need to
# be re-registered here.

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1]) + os.sep
# The same root, canonicalised the way the platform does it: ``realpath``
# (follows symlinks and junctions, and expands 8.3 short names) then
# ``normcase`` (case- and slash-folded on Windows, exact elsewhere). Frame
# filenames are canonicalised the same way before the prefix test — see
# _is_project_frame for why a raw prefix fails.
_PROJECT_ROOT_FOLDED = os.path.normcase(os.path.realpath(_PROJECT_ROOT))
# This module's own namespace. The guards exclude their own frames by
# identity against it, never by path: the path a frame carries is the
# spelling of the FIRST compile of conftest in this checkout (pytest execs
# its rewritten conftest bytecode without fixing the file name), so a
# checkout entered later by another spelling — an 8.3 short name, a
# junction — named the conftest's own frames as the product call.
_CONFTEST_GLOBALS = globals()
_API_KEY_ENV_VARS = (
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "XAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "DASHSCOPE_API_KEY",
    "DASHSCOPE_CN_API_KEY",
    "ZHIPU_API_KEY",
    "ZHIPU_CN_API_KEY",
    "MINIMAX_API_KEY",
    "MINIMAX_CN_API_KEY",
    "OPENROUTER_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "ALPHA_VANTAGE_API_KEY",
)


@pytest.fixture(autouse=True)
def _dummy_api_keys(monkeypatch):
    for env_var in _API_KEY_ENV_VARS:
        # `or` not a .get default: an env var present but empty (e.g. a key left
        # blank in a .env copied from .env.example) must still get the placeholder.
        monkeypatch.setenv(env_var, os.environ.get(env_var) or "placeholder")


class NetworkAccessError(RuntimeError):
    """A unit test attempted real network I/O."""


def _is_project_frame(filename: str) -> bool:
    """Is this stack frame the repo's own code rather than a dependency's?

    A virtualenv created inside the repo tree (``.venv/``) puts its
    ``site-packages`` "under the project root", so the prefix alone also
    matches pytest and plugin internals. The guard's own frames are excluded
    for the same reason: they sit between the test and the refused call.

    Both sides are canonicalised (``realpath`` + ``normcase``) before the
    prefix test, never compared as raw text. A frame's filename carries the
    spelling the module was IMPORTED by: ``c:\\…`` from a VSCode terminal
    where ``resolve()`` says ``C:\\…`` (2026-11-29), an 8.3 short name or a
    junction path (2026-12-13). A raw prefix recognised none of them — the
    guards still refused, but their record named the test (or nothing)
    instead of the product call that made the touch.
    """
    # Only an absolute spelling is a file: ``<frozen runpy>``, ``<string>`` and
    # the like are code objects without one (and must not become "project
    # frames" by being resolved against the working directory).
    if not isinstance(filename, str) or not filename or not os.path.isabs(filename):
        return False
    try:
        folded = os.path.normcase(os.path.realpath(filename))
    except (OSError, ValueError):
        return False
    if not folded.startswith(_PROJECT_ROOT_FOLDED):
        return False
    parts = folded[len(_PROJECT_ROOT_FOLDED):].replace("\\", "/").split("/")
    return not any(part in ("site-packages", "dist-packages") for part in parts)


def _project_frames(limit: int = 6) -> list[str]:
    """The innermost project frames of the current stack, innermost first.

    This module's own frames (the guard that is refusing, its fixtures and
    their closures) are skipped by namespace identity; dependency frames by
    :func:`_is_project_frame`. Walked with ``sys._getframe`` rather than
    ``traceback.extract_stack`` because only a real frame knows its
    ``f_globals``.
    """
    frames: list[str] = []
    frame = sys._getframe(1)
    while frame is not None and len(frames) < limit:
        code = frame.f_code
        if frame.f_globals is not _CONFTEST_GLOBALS and _is_project_frame(code.co_filename):
            location = os.path.relpath(os.path.realpath(code.co_filename), _PROJECT_ROOT)
            frames.append(f"{location}:{frame.f_lineno} {code.co_name}")
        frame = frame.f_back
    return frames


class NetworkGuard:
    """Refuse and record real outbound network I/O while installed.

    Mocking a vendor *function* is not the same as being offline. Round-16's
    socket audit found 22 tests whose vendor seam was only partly patched
    (``_cik_for_ticker`` imported into ``sec_ownership``, an unstubbed Tavily
    ``requests.post``, prefetch threads outliving the test). They were green
    on a dev box whose proxy was up — the request really went out — and turned
    red the day the proxy was down.

    Three transport layers are covered, because a vendor only has to sit on
    one that is not covered to walk past the others:

    * ``socket.socket.connect`` / ``connect_ex`` — requests / urllib3 / httpx
      (sync) / PySocks, including the hop to the loopback proxy itself;
    * ``BaseProactorEventLoop.sock_connect`` — Windows' default asyncio loop
      connects through ``ConnectEx`` and never calls ``socket.connect``;
    * ``curl_cffi`` sessions — libcurl opens its own sockets. yfinance builds
      a curl_cffi session whenever the package is installed, and the package
      is a hard dependency of yfinance.

    Two mechanisms, because most vendors catch ``Exception`` and degrade:

    * the refused call raises :class:`NetworkAccessError` where it is made;
    * every attempt is *recorded* and re-checked at teardown
      (:meth:`assert_offline`), so an attempt whose exception the code under
      test swallowed still fails the test.

    Windows has no AF_UNIX socketpair: the stdlib emulates it with a loopback
    listener + ``connect()``. That call is in-process plumbing (anyio's
    TestClient portal, asyncio / multiprocessing self-pipes), so connections
    made from inside ``socket.socketpair()`` are let through — a loopback
    address alone is NOT a pass, because the dev-box proxy is loopback too.

    Limits, by design: in-process only (a child interpreter started by a test
    does not inherit it) and it does not intercept DNS resolution.
    """

    def __init__(self) -> None:
        self.attempts: list[str] = []
        self._in_socketpair = threading.local()

    def _refuse(self, what: str) -> NetworkAccessError:
        """Record ``what`` and return the exception for the caller to raise."""
        # Innermost project frames only: they name the vendor seam to mock.
        frames = _project_frames()
        self.attempts.append(f"{what} via {' <- '.join(frames)}")
        return NetworkAccessError(
            f"test attempted real network I/O ({what}); mock the vendor seam "
            "instead (see _hermetic_no_network in tests/conftest.py)"
        )

    def install(self, monkeypatch) -> None:
        real_connect = socket.socket.connect
        real_socketpair = socket.socketpair

        def _socketpair(*args, **kwargs):
            self._in_socketpair.active = True
            try:
                return real_socketpair(*args, **kwargs)
            finally:
                self._in_socketpair.active = False

        def _connect(sock, address):
            if getattr(self._in_socketpair, "active", False):
                return real_connect(sock, address)
            raise self._refuse(f"connect to {address!r}")

        def _connect_ex(sock, address):
            _connect(sock, address)  # raises before any errno is computed

        monkeypatch.setattr(socket, "socketpair", _socketpair)
        monkeypatch.setattr(socket.socket, "connect", _connect)
        monkeypatch.setattr(socket.socket, "connect_ex", _connect_ex)

        if sys.platform == "win32":
            from asyncio import proactor_events

            async def _sock_connect(loop, sock, address):
                raise self._refuse(f"asyncio connect to {address!r}")

            monkeypatch.setattr(
                proactor_events.BaseProactorEventLoop, "sock_connect", _sock_connect
            )

        try:
            from curl_cffi import requests as curl_requests
        except ImportError:  # pragma: no cover - depends on the environment
            pass
        else:
            def _curl_request(session, *args, **kwargs):
                method = args[0] if args else kwargs.get("method", "?")
                url = args[1] if len(args) > 1 else kwargs.get("url", "?")
                raise self._refuse(f"curl_cffi {method} {url}")

            for cls in (curl_requests.Session, curl_requests.AsyncSession):
                monkeypatch.setattr(cls, "request", _curl_request)

    def assert_offline(self) -> None:
        if self.attempts:
            pytest.fail(
                f"{len(self.attempts)} real network attempt(s) made during this "
                "test (the error was swallowed, so the body may have passed):\n  "
                + "\n  ".join(self.attempts[:8]),
                pytrace=False,
            )


@pytest.fixture(autouse=True)
def _hermetic_no_network(monkeypatch, request):
    """Keep the suite offline: install :class:`NetworkGuard` around every test.

    Yields the guard, so a test can request this fixture by name to inspect
    ``attempts``. ``integration`` tests (``-m integration``) are the opt-out.
    """
    if request.node.get_closest_marker("integration") is not None:
        yield None
        return
    guard = NetworkGuard()
    guard.install(monkeypatch)
    yield guard
    guard.assert_offline()


class LedgerAccessError(RuntimeError):
    """A test opened a ledger DB outside pytest's temporary directory."""


class LedgerGuard:
    """Refuse and record ledger DB opens outside pytest's tmp area while installed.

    conftest points ``ledger_db_path`` at a per-test tmp file — in the main
    thread's context only. The config is a ContextVar, and a thread started
    with a plain ``threading.Thread`` begins with an EMPTY context: inside such
    a worker ``get_config()`` returns DEFAULT_CONFIG, i.e. the registry flag on
    and the default ledger path — on a dev box the developer's real
    ``~/.yialpha/ledger/portfolio.db``. Two warmer tests ran on a bare thread and
    appended a fake TSLAUSDT row to that file on every full run (536 rows by
    2026-11-29); a third test opened it outright. All three were green, and CI
    could not see any of it (a runner's home is throwaway).

    Two seams: ``yialpha.ledger.sqlite._connect``, where the package opens its
    ledger, and ``sqlite3.connect`` itself (2026-12-13: a hand-written
    ``sqlite3.connect(<real home>/x.db)`` was seen by neither guard, and
    ``importlib.reload(yialpha.ledger.sqlite)`` rebinds ``_connect`` and
    unseats the first seam). The package's seam allows a target when it is an
    in-memory or anonymous temporary database, or its path resolves under
    pytest's basetemp for this session — ``tmp_path``, ``tmp_path_factory``
    and ``tmpdir`` all live there — whatever thread makes the call and
    whether the open is read-only or not. The raw seam refuses only a target
    under the developer's real ``~/.yialpha``: elsewhere a raw database is
    not necessarily a ledger (coverage's data file is one). A ``file:`` URI
    is judged by its path.

    Two mechanisms, as for :class:`NetworkGuard`, because the ledger writers
    are fail-soft and swallow ``Exception``:

    * the refused open raises :class:`LedgerAccessError` where it is made;
    * every attempt is *recorded* and re-checked at teardown
      (:meth:`assert_isolated`), so an attempt whose exception the code under
      test swallowed still fails the test.

    Limit, by design: in-process only. A child interpreter started by a test
    resolves its own default and is not covered.
    """

    def __init__(self, root: Path) -> None:
        self.attempts: list[str] = []
        self._root = root

    def _refuse(self, path: str) -> LedgerAccessError:
        # Innermost project frames only: they name the call that resolved the
        # wrong path.
        frames = _project_frames()
        self.attempts.append(f"open ledger {path} via {' <- '.join(frames)}")
        return LedgerAccessError(
            f"test opened a ledger DB outside pytest's tmp dir ({path}); point "
            "ledger_db_path under tmp_path — a thread started without "
            "copy_context() resolves DEFAULT_CONFIG instead (see _hermetic_ledger "
            "in tests/conftest.py)"
        )

    @staticmethod
    def _uri_path(uri: str) -> str:
        """The path a SQLite ``file:`` URI names, by SQLite's own rules:
        ``file::memory:?cache=shared`` → ``:memory:``; ``file:///C:/x.db`` →
        ``C:/x.db``; ``file://server/share/x.db`` → a UNC path. Percent-
        escapes are decoded."""
        from urllib.parse import unquote, urlparse

        parsed = urlparse(uri)
        path = unquote(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            path = "//" + parsed.netloc + path
        if re.match(r"^/[A-Za-z]:", path):
            path = path[1:]
        return path

    def _target(self, database) -> str:
        """The path a connect argument names: bytes decoded, a ``file:`` URI
        reduced to its path (``file:/x.db?mode=ro`` → ``/x.db``)."""
        value = os.fsdecode(database) if isinstance(database, bytes) else str(database)
        if value.startswith("file:"):
            value = self._uri_path(value)
        return value

    def _inside(self, target: str) -> bool:
        # An in-memory database and the anonymous temporary one have no file.
        if target in (":memory:", ""):
            return True
        try:
            return Path(target).resolve().is_relative_to(self._root)
        except OSError:
            return False

    def install(self, monkeypatch) -> None:
        import sqlite3

        from yialpha.ledger import sqlite as ledger_sqlite

        real_connect = ledger_sqlite._connect
        real_sqlite_connect = sqlite3.connect
        target, inside = self._target, self._inside

        def _connect(path, *, readonly):
            named = target(path)
            if not inside(named):
                raise self._refuse(named)
            return real_connect(path, readonly=readonly)

        def _sqlite_connect(database, *args, **kwargs):
            # Raw SQLite is this guard's business only under the developer's
            # real data home — SQLite opens the file itself, so the data-home
            # guard cannot see it. Anywhere else a raw connect is not
            # necessarily a ledger: pytest-cov's own data file is a SQLite
            # database opened in the working directory, and refusing it took
            # every ``--cov`` run down with an INTERNALERROR (2026-12-13).
            named = target(database)
            if named not in (":memory:", "") and _under_real_data_home(named):
                raise self._refuse(f"{named} (sqlite3.connect)")
            return real_sqlite_connect(database, *args, **kwargs)

        monkeypatch.setattr(ledger_sqlite, "_connect", _connect)
        monkeypatch.setattr(sqlite3, "connect", _sqlite_connect)

    def assert_isolated(self) -> None:
        if self.attempts:
            pytest.fail(
                f"{len(self.attempts)} ledger DB open(s) outside pytest's tmp dir "
                "during this test (the error was swallowed, so the body may have "
                "passed):\n  " + "\n  ".join(self.attempts[:8]),
                pytrace=False,
            )


@pytest.fixture(autouse=True)
def _hermetic_ledger(monkeypatch, request, tmp_path_factory):
    """Keep the suite out of the developer's real ledger: install
    :class:`LedgerGuard` around every test.

    Yields the guard, so a test can request this fixture by name to inspect
    ``attempts``. ``integration`` tests (``-m integration``) are the opt-out.
    A test that starts a worker thread has to carry its context into it
    (``threading.Thread(target=copy_context().run, args=(fn, ...))``); the
    guard fails the test otherwise.
    """
    if request.node.get_closest_marker("integration") is not None:
        yield None
        return
    guard = LedgerGuard(tmp_path_factory.getbasetemp().resolve())
    guard.install(monkeypatch)
    yield guard
    guard.assert_isolated()


# The developer's real data home, resolved once at import — before any test
# can repoint HOME at a temporary directory.
_REAL_DATA_HOME = (Path.home() / ".yialpha").resolve()


def _under_real_data_home(path_text: str) -> bool:
    """Whether a path written as text resolves under the real data home (a
    name that cannot be resolved counts as under it: refused, not waved
    through)."""
    try:
        return Path(path_text).resolve().is_relative_to(_REAL_DATA_HOME)
    except (OSError, ValueError):
        return True


class DataHomeAccessError(RuntimeError):
    """A test touched the developer's real data home (``~/.yialpha``)."""


def _without_extended_prefix(text: str) -> str:
    """Drop the ``\\\\?\\`` (and ``\\\\?\\UNC\\``) prefix: ``resolve()`` keeps
    it, and the result then compares unequal to the same path written the
    normal way."""
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    if text.startswith("\\\\?\\"):
        return text[4:]
    return text


class DataHomeGuard:
    """Refuse and record filesystem touches of the developer's real data home.

    conftest isolates the vendor cache, the ledger and the other per-test state
    in the main thread's context only. Whatever slips past that lands here: a
    config key nobody isolated (``results_dir`` — five ``BatchRunner`` tests
    took their run locks in ``~/.yialpha/logs/.run_locks``), a module constant
    resolved from the environment at import (``web.store.REPORTS_ROOT`` — the
    app lifespan created ``~/.yialpha/logs/reports`` for every ``TestClient``),
    or a bare thread reading DEFAULT_CONFIG.

    Transport level, as for :class:`NetworkGuard`. On any thread while the
    test is alive, reads as well as writes, a path that resolves under the
    real ``~/.yialpha`` is refused at:

    * directory creation — ``pathlib.Path.mkdir``, ``os.mkdir``, ``os.makedirs``;
    * file opens — ``open`` (so ``Path.open`` / ``read_text`` / ``write_text``)
      and ``os.open`` (so ``Path.touch`` and every lock file);
    * directory listings — ``os.listdir`` and ``os.scandir`` (so ``os.walk``,
      ``Path.iterdir`` and ``Path.glob``), plus the seam Python 3.13 lists for
      ``Path.glob`` through, which is bound to the original at import;
    * the other mutating ``os`` calls — ``remove`` / ``unlink``, ``rename`` /
      ``replace``, ``rmdir``, ``truncate``, ``utime``, ``chmod``, ``link``,
      ``symlink``.

    Two mechanisms, because most vendors catch ``Exception`` and degrade:

    * the refused call raises :class:`DataHomeAccessError` where it is made;
    * every attempt is *recorded* and re-checked at teardown
      (:meth:`assert_untouched`), so an attempt whose exception the code under
      test swallowed still fails the test.

    Limits, by design: in-process only (a child interpreter started by a test
    is covered by :class:`ChildLaunchGuard` only for the analysis entry
    points); a worker thread that outlives its test is not covered — the
    wrappers are removed at teardown (the full suite recorded 0 such touches
    on 2026-12-13); a junction or symlink alias of the home and a relative
    path spelled without ``.yialpha`` after ``os.chdir`` are not caught by the
    cheap gate; stdlib modules that bound ``open`` at import (``tokenize``,
    ``bz2``) and ``importlib``'s ``_io.FileIO`` are not wrapped (no product
    code reaches them with a data-home path); SQLite opens its files itself
    (``sqlite3.connect`` and the ledger seam are wrapped by
    :class:`LedgerGuard`); and ``stat`` is not wrapped — every import and
    path check goes through it, and an existence check reads no content.

    Which guard speaks: a real write leak through the ledger API fires THIS
    guard first (``get_connection()`` creates the directory before it opens
    the file), so the message is ``DataHomeAccessError``; a read-only open
    reaches the ledger guard (``LedgerAccessError``).
    """

    _MUTATORS = (
        "remove", "unlink", "rename", "replace", "rmdir",
        "truncate", "utime", "chmod", "link", "symlink",
    )

    def __init__(self, home: Path) -> None:
        self.attempts: list[str] = []
        self._home = home

    def _refuse(self, what: str, path) -> DataHomeAccessError:
        # Innermost project frames only: they name the call to repoint.
        frames = _project_frames()
        self.attempts.append(f"{what} {path} via {' <- '.join(frames)}")
        return DataHomeAccessError(
            f"test touched the developer's real data home ({what} {path}); point "
            "the config key or module root at tmp_path, and start worker threads "
            "under copy_context() (see _hermetic_data_home in tests/conftest.py)"
        )

    def _under_home(self, path) -> bool:
        if isinstance(path, int) or path is None:  # a file descriptor
            return False
        try:
            text = os.fsdecode(path) if isinstance(path, bytes) else os.fspath(path)
        except TypeError:
            return False
        # Cheap gate, folded: the file system is case-insensitive on Windows,
        # so ".YIALPHA" is the real home too. A relative path carries no such
        # spelling and is left to the resolve, which is the rule.
        if ".yialpha" not in text.lower() and os.path.isabs(text):
            return False
        try:
            resolved = Path(_without_extended_prefix(os.path.expanduser(text))).resolve()
            return resolved.is_relative_to(self._home)
        except (OSError, ValueError):
            return True  # a name that cannot be resolved is refused, not waved through

    def install(self, monkeypatch) -> None:
        under, refuse = self._under_home, self._refuse
        real_mkdir, real_os_mkdir, real_os_makedirs = Path.mkdir, os.mkdir, os.makedirs
        real_open, real_os_open = builtins.open, os.open

        def _mkdir(self, *args, **kwargs):
            if under(self):
                raise refuse("create directory", self)
            return real_mkdir(self, *args, **kwargs)

        def _os_mkdir(path, *args, **kwargs):
            if under(path):
                raise refuse("create directory", path)
            return real_os_mkdir(path, *args, **kwargs)

        def _os_makedirs(name, *args, **kwargs):
            if under(name):
                raise refuse("create directory", name)
            return real_os_makedirs(name, *args, **kwargs)

        def _open(file, mode="r", *args, **kwargs):
            if under(file):
                raise refuse("open", file)
            return real_open(file, mode, *args, **kwargs)

        def _os_open(path, *args, **kwargs):
            if under(path):
                raise refuse("open", path)
            return real_os_open(path, *args, **kwargs)

        def _mutator(name):
            real = getattr(os, name)

            def _wrapped(*args, **kwargs):
                # rename / replace take two paths; either may be the keyword form.
                for candidate in (*args, kwargs.get("path"), kwargs.get("src"), kwargs.get("dst")):
                    if under(candidate):
                        raise refuse(name, candidate)
                return real(*args, **kwargs)

            return _wrapped

        def _listdir(path="."):
            if under(path):
                raise refuse("list directory", path)
            return real_listdir(path)

        def _scandir(path="."):
            if under(path):
                raise refuse("list directory", path)
            return real_scandir(path)

        real_listdir, real_scandir = os.listdir, os.scandir
        monkeypatch.setattr(Path, "mkdir", _mkdir)
        monkeypatch.setattr(os, "mkdir", _os_mkdir)
        monkeypatch.setattr(os, "makedirs", _os_makedirs)
        # pathlib opens files through io.open, everything else through the
        # builtin — except the stdlib modules that bound ``open`` at import
        # (tokenize, bz2) and importlib's _io.FileIO, which no product code
        # reaches with a data-home path.
        monkeypatch.setattr(builtins, "open", _open)
        monkeypatch.setattr(io, "open", _open)
        monkeypatch.setattr(os, "open", _os_open)
        monkeypatch.setattr(os, "listdir", _listdir)
        monkeypatch.setattr(os, "scandir", _scandir)
        # Python 3.13's Path.glob lists through a method bound to the original
        # os.scandir when glob was imported, so replacing os.scandir is not enough.
        if hasattr(glob, "_StringGlobber"):
            monkeypatch.setattr(glob._StringGlobber, "scandir", staticmethod(_scandir))
        for name in self._MUTATORS:
            monkeypatch.setattr(os, name, _mutator(name))

    def assert_untouched(self) -> None:
        if self.attempts:
            pytest.fail(
                f"{len(self.attempts)} touch(es) of the developer's real data home "
                "during this test (the error was swallowed, so the body may have "
                "passed):\n  " + "\n  ".join(self.attempts[:8]),
                pytrace=False,
            )


@pytest.fixture(autouse=True)
def _hermetic_data_home(monkeypatch, request):
    """Keep the suite out of the developer's real ``~/.yialpha``: install
    :class:`DataHomeGuard` around every test.

    Yields the guard, so a test can request this fixture by name to inspect
    ``attempts``. ``integration`` tests (``-m integration``) are the opt-out.
    """
    if request.node.get_closest_marker("integration") is not None:
        yield None
        return
    guard = DataHomeGuard(_REAL_DATA_HOME)
    guard.install(monkeypatch)
    yield guard
    guard.assert_untouched()


class ChildAnalysisError(RuntimeError):
    """A test tried to start a real analysis child against the real data home."""


#: Entry points that run an analysis and write reports, state logs and ledger
#: rows into whatever data home they resolve from their environment.
_ANALYSIS_ENTRIES = frozenset({
    "run_batch.py", "run_robust.py", "run_baseline.py", "analyze_window.py",
})


def _argv_names(args) -> set[str]:
    """File names on a command line (list form, one shell string, or one path)."""
    if isinstance(args, (str, bytes)):
        parts = shlex.split(os.fsdecode(args))
    elif isinstance(args, os.PathLike):  # Popen(Path(...)) is a valid command
        parts = [os.fsdecode(args)]
    else:
        parts = [
            os.fsdecode(a) if isinstance(a, (bytes, os.PathLike)) else str(a)
            for a in (args or ())
        ]
    return {part.replace("\\", "/").rsplit("/", 1)[-1] for part in parts}


class ChildLaunchGuard:
    """Refuse an analysis child whose data home is not redirected into pytest's
    temporary directory.

    The three guards above are process-wide monkeypatches: a child interpreter
    started by a test does not inherit them (each one says so under "Limits").
    That hole was reached on 2026-12-13 — a new test drove ``run_robust.py``
    without stubbing the child launch, and a real ``run_batch.py`` ran for two
    minutes against the developer's real ``~/.yialpha``: eleven cached LLM
    responses, refreshed vendor caches, a run lock and ledger rows.

    One seam: ``subprocess.Popen`` (``subprocess.run`` and friends go through
    it). A command line that names one of :data:`_ANALYSIS_ENTRIES` is refused
    unless the child's environment points ``USERPROFILE`` or ``HOME`` at a
    directory under pytest's basetemp — the documented way to run a real entry
    point from a test (``results_dir``, the caches, the ledger and the state
    logs all follow the home). Anything else is started untouched.

    Limits, by design: a holder of the original ``Popen`` class taken before
    the fixture ran (``from subprocess import Popen`` at import time in a
    module the test does not re-patch) is not covered, and neither is a
    process started through ``os.system`` or a C extension.
    """

    def __init__(self, basetemp: Path) -> None:
        self.attempts: list[str] = []
        self._basetemp = basetemp

    def reason(self, args, env) -> str:
        """Why this launch is refused; ``""`` when it is allowed."""
        if not _argv_names(args) & _ANALYSIS_ENTRIES:
            return ""
        child_env = os.environ if env is None else env
        home = child_env.get("USERPROFILE") or child_env.get("HOME") or ""
        if home:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                if Path(os.path.expanduser(home)).resolve().is_relative_to(self._basetemp):
                    return ""
        return (
            f"test tried to start a real analysis child {args!r} against the developer's "
            f"data home (child USERPROFILE/HOME={home!r} is not under pytest's tmp dir "
            f"{self._basetemp}); stub the child launch (subprocess.Popen) instead, or "
            "point the child's USERPROFILE and HOME at tmp_path — see _hermetic_children "
            "in tests/conftest.py"
        )

    def install(self, monkeypatch) -> None:
        real_popen = subprocess.Popen

        def _popen(args, *popen_args, **kwargs):
            reason = self.reason(args, kwargs.get("env"))
            if reason:
                frames = _project_frames()
                self.attempts.append(f"{args!r} via {' <- '.join(frames)}")
                raise ChildAnalysisError(reason)
            return real_popen(args, *popen_args, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", _popen)

    def assert_none_started(self) -> None:
        if self.attempts:
            pytest.fail(
                f"{len(self.attempts)} real analysis child(ren) attempted during this "
                "test (the error was swallowed, so the body may have passed):\n  "
                + "\n  ".join(self.attempts[:8]),
                pytrace=False,
            )


@pytest.fixture(autouse=True)
def _hermetic_children(monkeypatch, request, tmp_path_factory):
    """Keep real analysis children out of the developer's data home: install
    :class:`ChildLaunchGuard` around every test.

    Yields the guard, so a test can request this fixture by name to inspect
    ``attempts``. ``integration`` tests (``-m integration``) are the opt-out.
    """
    if request.node.get_closest_marker("integration") is not None:
        yield None
        return
    guard = ChildLaunchGuard(tmp_path_factory.getbasetemp().resolve())
    guard.install(monkeypatch)
    yield guard
    guard.assert_none_started()


@pytest.fixture()
def logs_root(monkeypatch, tmp_path):
    """Point the web store and the app's ``/reports`` mount at a per-test logs
    root (never ``~/.yialpha``).

    Request this from every fixture or test that enters the app's lifespan
    (``TestClient(app)`` as a context manager) or reads the store. Left at its
    default, the store lists the developer's real logs and the lifespan creates
    ``~/.yialpha/logs/reports`` on startup.

    The mount is rebuilt, not repointed: ``web/app.py`` constructs its
    ``StaticFiles`` with the directory it sees at import, so patching
    ``store.REPORTS_ROOT`` alone moves only the lifespan's ``mkdir``. A
    ``/reports`` request then works only where that import-time directory
    happens to exist — on a fresh machine it does not, and StaticFiles answers
    500 instead of 404.
    """
    from fastapi.staticfiles import StaticFiles
    from starlette.routing import Mount

    from web import store
    from web.app import app

    root = tmp_path / "logs"
    monkeypatch.setattr(store, "LOGS_ROOT", root)
    monkeypatch.setattr(store, "REPORTS_ROOT", root / "reports")
    reports_mount = next(r for r in app.routes if isinstance(r, Mount) and r.name == "reports")
    monkeypatch.setattr(
        reports_mount, "app", StaticFiles(directory=str(root / "reports"), check_dir=False)
    )
    return root


@pytest.fixture(autouse=True)
def _isolate_config():
    """Reset the dataflows config before and after each test.

    ``set_config`` merges (it never clears keys absent from the override), so a
    test that sets e.g. ``tool_vendors`` would otherwise leak into later tests
    and make routing behavior order-dependent. Reset the context outright so
    every test starts from a clean DEFAULT_CONFIG.
    """
    from yialpha.dataflows.config import reset_config

    reset_config()
    yield
    reset_config()


@pytest.fixture(autouse=True)
def _isolated_vendor_cache(_isolate_config, tmp_path):
    """Point ``data_cache_dir`` at a per-test tmp directory.

    Vendor disk caches (OHLCV per-symbol CSVs, sec/fred/alphavantage/yfnews)
    must never read from — or write into — the
    developer's real ``~/.yialpha/cache`` during tests: a fresh real-world
    cache file would bypass a test's mocked network path, and a mocked
    response would pollute the real cache. Tests that manage their own
    cache dir call ``set_config`` in the test body, which runs after this
    fixture and therefore wins.

    Takes ``_isolate_config`` as an explicit argument so this fixture's
    ``set_config`` is guaranteed to run after the config reset (previously
    only guaranteed by alphabetical autouse ordering).
    """
    from yialpha.dataflows.config import set_config

    set_config({"data_cache_dir": str(tmp_path / "vendor-cache")})


@pytest.fixture()
def mock_llm_client():
    client = MagicMock()
    client.get_llm.return_value = MagicMock()
    with patch(
        "yialpha.llm_clients.factory.create_llm_client",
        return_value=client,
    ):
        yield client


@pytest.fixture(autouse=True)
def _isolated_binance_history_memo():
    """Drop the in-process Binance closed-window memo around every test.

    Without the reset, a mocked page fetched by an earlier test would serve
    every later test whose fetch lands on the same (path, params, window)
    key, and that test's own mock would never fire.
    """
    from yialpha.dataflows.binance import reset_history_memo_for_test

    reset_history_memo_for_test()
    yield
    reset_history_memo_for_test()


@pytest.fixture(autouse=True)
def _isolated_quality_run_context():
    """Reset the data-quality sentinel ContextVars around every test.

    ``record_sentinel`` lazily *sets* a fresh event list in the calling
    context when none is bound (production always binds one via
    ``ensure_run_context`` at graph submit and clears it via ``reset_quality``
    after the snapshot). A test that exercises a sentinel-recording failure
    path without going through the graph therefore leaves that list bound in
    the shared pytest context, and any LATER test that reads
    ``snapshot_quality()`` — e.g. a direct ``_apply_risk_overlay`` call —
    classifies the stale events as this run's own DEGRADED evidence
    (observed: test_atr_memoization.py → test_candidate_authority.py
    ordering flipped APPROVED tickets to VETOED; each file passes alone).
    """
    from yialpha.dataflows.quality import reset_quality

    reset_quality()
    yield
    reset_quality()


@pytest.fixture(autouse=True)
def _perp_bundle_off_by_default(_isolate_config):
    """Hermetic tests: the deterministic perp market bundle (default ON in
    production for crypto_perp market analysts) issues real network
    prefetches. Keep it OFF here unless a test explicitly opts in with
    mocked fetchers (``set_config({"perp_market_bundle": True})`` in the
    test body — set_config merges, so the opt-in wins over this fixture).

    Depends on ``_isolate_config`` explicitly (its reset restores the
    production default True, so this fixture must run after it — previously
    only guaranteed by alphabetical autouse ordering).
    """
    from yialpha.dataflows.config import set_config

    set_config({"perp_market_bundle": False})
    yield


@pytest.fixture(autouse=True)
def _runtime_prefetch_bundles_off(_isolate_config):
    """Hermetic tests: the deterministic fundamentals bundle (default ON in
    production) issues real vendor prefetches through the router. Keep it
    OFF here unless a test explicitly opts in with mocked fetchers
    (``set_config({"fundamentals_bundle": True})`` in the test body —
    set_config merges, so the opt-in wins over this fixture).

    Takes ``_isolate_config`` as an explicit argument: the reset there
    restores the production default True, so this fixture must run after it
    to hold the flags off. (Previously this ordering was only guaranteed by
    alphabetical autouse ordering — the fixture was *named* to sort after
    ``_isolate_config``; the explicit dependency makes it name-independent.)
    """
    from yialpha.dataflows.config import set_config

    # Advisory regime_context fetches OHLCV independently of regime_state.
    # Tests exercising that feature must opt in with their own mocked data.
    set_config({"fundamentals_bundle": False, "regime_context": False})
    yield


@pytest.fixture(autouse=True)
def _optional_crypto_categories_off(_isolate_config):
    """Hermetic tests: optional crypto categories default OFF in production,
    but a dev-box ``.env`` (``YIALPHA_CRYPTO_NATIVE=true`` /
    ``YIALPHA_CRYPTO_FEAR_GREED=true``) is baked into ``DEFAULT_CONFIG`` at
    import time, so ``reset_config`` restores the *dev* defaults, not the
    production ones — and flag-off contracts (e.g. crypto runs drop the
    fundamentals analyst) go red locally while CI stays green. Pin both to
    the production default; tests opt in with ``set_config`` in the body
    (set_config merges, so the opt-in wins over this fixture). Takes
    ``_isolate_config`` as an explicit argument: the reset there re-bakes
    the .env values, so this fixture must run after it (previously only
    guaranteed by alphabetical autouse ordering).
    """
    from yialpha.dataflows.config import set_config

    set_config({"crypto_native": False, "crypto_fear_greed": False})
    yield


@pytest.fixture(autouse=True)
def _runtime_ledger_isolated(_isolate_config, tmp_path):
    """Point the V2 ledger DB at a per-test tmp file and hold the V2.1/V2.2
    record/shadow flags OFF (production defaults are ON).

    Same contract as ``_perp_bundle_off_by_default`` /
    ``_runtime_prefetch_bundles_off``: tests opt in with ``set_config`` in
    the test body (set_config merges, so the opt-in wins). Takes
    ``_isolate_config`` as an explicit argument: the reset there restores
    the production defaults, so this fixture must run after it to hold them
    off (previously only guaranteed by alphabetical autouse ordering). The
    ledger connection cache is dropped around each test so a connection
    opened for the previous test's tmp path never serves the current test.
    """
    from yialpha.dataflows.config import set_config
    from yialpha.ledger.sqlite import reset_ledger_state_for_test

    set_config(
        {
            "ledger_db_path": str(tmp_path / "ledger" / "portfolio.db"),
            "instrument_registry": False,
            "prediction_ledger": False,
            "stock_perp_fair_value": False,
            "regime_state": False,
            "positioning_split": False,
            "onchain_evidence": False,
            "portfolio_control_mode": "legacy",
            "portfolio_positions_file": "",
        }
    )
    reset_ledger_state_for_test()
    yield
    reset_ledger_state_for_test()


@pytest.fixture(autouse=True)
def _hermetic_perp_overlay_mark(monkeypatch):
    """The perp risk overlay's Mark Reference bullet fetches mark klines
    (network). Stub it to None (the production fail-soft degradation) so any
    test running the perp overlay stays hermetic; a test asserting the mark
    bullet monkeypatches the method with a value, which shadows this
    class-level stub.
    """
    from yialpha.graph.trading_graph import YiAlphaGraph

    monkeypatch.setattr(
        YiAlphaGraph, "_latest_mark_close", lambda self, t, d: None,
    )
    # The live stress advisory has its own five vendor requests. Historical
    # dates (older than the production 3-day window) never fetch, so those
    # keep the real renderer and its disclosure; recent dates get a stub.
    from datetime import date, datetime, timedelta

    _real_stress_line = YiAlphaGraph._render_stress_line

    def _hermetic_stress_line(self, ticker, trade_date):
        try:
            dt = datetime.strptime(trade_date, "%Y-%m-%d").date()
        except ValueError:
            dt = None
        if dt is None or dt < date.today() - timedelta(days=3):
            return _real_stress_line(ticker, trade_date)
        return "- **Derivatives Stress**: n/a (offline test)\n"

    monkeypatch.setattr(YiAlphaGraph, "_render_stress_line", _hermetic_stress_line)


@pytest.fixture(autouse=True)
def _hermetic_prediction_reference(monkeypatch):
    """Forecast acceptance cannot fetch live prices during offline tests.

    Default to explicit unavailable references. Reference-contract tests
    override these module-level vendor seams with their simulated bars.
    """
    import pandas as pd

    from yialpha.ledger import time_contract

    monkeypatch.setattr(time_contract, "binance_klines_frame", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(time_contract, "get_YFin_history_cached", lambda *a, **k: pd.DataFrame())
