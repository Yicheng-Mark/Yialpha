"""The suite's data-home guard (``tests/conftest.py::DataHomeGuard``) is itself tested.

The guard keeps the suite out of the developer's real ``~/.yialpha``. Its
refusals are exercised on a SECOND guard instance rooted at a stand-in home
under ``tmp_path``, so that a guard which regresses writes into pytest's
temporary directory and never into the developer's. The autouse guard around
each test stays installed the whole time and must record nothing.

The one test of the autouse instance itself (it is rooted at the real home)
only tries to read a file that does not exist: should the guard regress, the
call raises ``FileNotFoundError`` and the test fails without a side effect.

The guard class is taken from the autouse fixture's own instance rather than
imported from ``conftest``: pytest's module name for a conftest file depends on
the import mode, and a second copy of the module would mean a second,
different ``DataHomeAccessError``.
"""
from __future__ import annotations

import builtins
import io
import os
import re
import sys
from pathlib import Path

import pytest

import yialpha.default_config as default_config
from yialpha.batch.runner import serialized_run

_GUARD_MESSAGE = "developer's real data home"


def _stand_in_home(tmp_path):
    """A stand-in for ``~/.yialpha``, under ``tmp_path``."""
    home = tmp_path / "home" / ".yialpha"
    home.mkdir(parents=True)
    return home


def _swallow(fn):
    """Call ``fn`` and swallow the guard's error, exactly like a vendor whose
    ``except Exception`` degrades to NO_DATA would."""
    try:
        fn()
    except RuntimeError as exc:
        assert _GUARD_MESSAGE in str(exc), f"not the guard: {exc!r}"


@pytest.mark.unit
class TestGuardRefusesTouchesOfTheDataHome:
    def test_directory_creation_is_refused(self, _hermetic_data_home, tmp_path):
        home = _stand_in_home(tmp_path)
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            for refused in (
                lambda: (home / "logs" / "reports").mkdir(parents=True, exist_ok=True),
                lambda: os.mkdir(home / "cache"),
                lambda: os.makedirs(home / "memory" / "nested"),
            ):
                with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                    refused()
            assert len(guard.attempts) == 3
        finally:
            patcher.undo()
        # Listed only now: listing the home is refused too while the guard is up.
        assert list(home.iterdir()) == [], "a refused call must create nothing"
        assert _hermetic_data_home.attempts == []

    def test_file_opens_are_refused_for_writing_and_reading(
        self, _hermetic_data_home, tmp_path
    ):
        home = _stand_in_home(tmp_path)
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        target = home / "cache" / "bars.csv"
        try:
            for refused in (
                lambda: target.write_text("date,close"),
                lambda: target.touch(),
                lambda: open(target, "a"),  # noqa: SIM115 -- the open itself is what is refused
                lambda: os.open(target, os.O_CREAT | os.O_WRONLY),
                lambda: target.read_text(),
                lambda: open(target),  # noqa: SIM115 -- the builtin, not pathlib's io.open
            ):
                with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                    refused()
            assert not target.exists()
            assert len(guard.attempts) == 6
        finally:
            patcher.undo()
        assert _hermetic_data_home.attempts == []

    def test_directory_listings_are_refused(self, _hermetic_data_home, tmp_path):
        """A listing is how a test would read the developer's real runs: through
        ``os``, through pathlib's ``iterdir`` and through its ``glob`` (which
        Python 3.13 routes by a seam of its own)."""
        home = _stand_in_home(tmp_path)
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            for refused in (
                lambda: os.listdir(home),
                lambda: os.scandir(home),
                lambda: list(home.iterdir()),
                lambda: list(home.glob("*")),
                lambda: list(home.rglob("*.md")),
                lambda: len(list(os.walk(home))),
            ):
                with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                    refused()
            assert len(guard.attempts) == 6
        finally:
            patcher.undo()
        assert _hermetic_data_home.attempts == []

    def test_mutating_calls_are_refused(self, _hermetic_data_home, tmp_path):
        """Removal, renames into or out of the home, and ``rmdir`` — whichever
        side of the call names a path under the home."""
        home = _stand_in_home(tmp_path)
        stale = home / "stale.lock"
        stale.touch()  # before the guard goes up: a write under the home
        incoming = tmp_path / "incoming.lock"
        incoming.touch()
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            for refused in (
                lambda: os.remove(stale),
                lambda: os.unlink(stale),
                lambda: os.rename(stale, tmp_path / "moved.lock"),
                lambda: os.replace(incoming, home / "moved.lock"),
                lambda: os.rmdir(home),
            ):
                with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                    refused()
            assert stale.exists() and incoming.exists() and home.is_dir()
            assert len(guard.attempts) == 5
        finally:
            patcher.undo()
        assert _hermetic_data_home.attempts == []

    def test_run_locks_under_the_data_home_are_refused(
        self, _hermetic_data_home, tmp_path
    ):
        """The leak that motivated the guard: ``BatchRunner`` takes a run lock
        under ``<results_dir>/.run_locks``, so a config whose ``results_dir``
        is not a per-test directory locks inside the developer's home."""
        home = _stand_in_home(tmp_path)
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        config = {"data_cache_dir": str(tmp_path / "cache"), "results_dir": str(home / "logs")}
        try:
            with (
                pytest.raises(RuntimeError, match=_GUARD_MESSAGE),
                serialized_run(config, "AAPL", "2026-01-10", "stock"),
            ):
                pass
            [attempt] = guard.attempts
            frames = attempt.split(" via ", 1)[1].split(" <- ")
            # Innermost project frame first: the product function that resolved
            # the path ...
            assert re.fullmatch(
                r"yialpha[\\/]batch[\\/]runner\.py:\d+ serialized_run", frames[0]
            ), frames[0]
            # ... and the chain ends at the test itself, pytest / plugin internals
            # not being project frames even when the virtualenv lives INSIDE the
            # repo tree.
            assert frames[-1].endswith("test_run_locks_under_the_data_home_are_refused"), frames[-1]
            assert not any(
                "site-packages" in frame or "dist-packages" in frame for frame in frames
            ), frames
        finally:
            patcher.undo()
        assert list(home.iterdir()) == [], "the lock directory was never created"
        assert _hermetic_data_home.attempts == []

    def test_everything_outside_the_data_home_is_left_alone(self, _hermetic_data_home, tmp_path):
        home = _stand_in_home(tmp_path)
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            work = tmp_path / "work" / "nested"
            os.makedirs(work)
            (work / "a.txt").write_text("ok", encoding="utf-8")
            (work / "a.txt").rename(work / "b.txt")
            assert (work / "b.txt").read_text(encoding="utf-8") == "ok"
            (work / "b.txt").unlink()
            (work / "empty").mkdir()
            os.rmdir(work / "empty")
            # A path that merely CONTAINS the name — the guard looks at where the
            # path resolves, and pytest's own tmp tree may hold a fake home.
            lookalike = tmp_path / "home.bak" / ".yialpha"
            lookalike.mkdir(parents=True)
            # Both names of the builtin stay one function under the guard.
            assert io.open is builtins.open
            guard.assert_untouched()
        finally:
            patcher.undo()
        assert guard.attempts == []
        assert _hermetic_data_home.attempts == []

    def test_the_autouse_guard_is_armed_for_the_real_home(self, _hermetic_data_home):
        """A read of a file that does not exist: refused by the guard, and —
        were the guard to regress — a ``FileNotFoundError`` that fails this
        test without touching anything."""
        target = Path(default_config._YIALPHA_HOME) / "guard-must-not-exist"
        with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
            open(target)  # noqa: SIM115 -- the open itself is what is refused
        [attempt] = _hermetic_data_home.attempts
        assert attempt.startswith(f"open {target} via ")
        _hermetic_data_home.attempts.clear()  # this test IS the attempt


@pytest.mark.unit
class TestGuardTeardown:
    def test_a_refusal_the_code_swallowed_still_fails_the_test(
        self, _hermetic_data_home, tmp_path
    ):
        home = _stand_in_home(tmp_path)
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            _swallow(lambda: (home / "logs" / "report.md").write_text("x"))
            assert len(guard.attempts) == 1, "the attempt must have been recorded"
            with pytest.raises(pytest.fail.Exception, match="1 touch\\(es\\)"):
                guard.assert_untouched()
            # The check is on the record, not on what the body caught.
            guard.attempts.clear()
            guard.assert_untouched()
        finally:
            patcher.undo()
        assert _hermetic_data_home.attempts == []


@pytest.mark.unit
class TestGuardRefusesTheRest:
    def test_the_other_mutating_os_calls_are_refused(self, _hermetic_data_home, tmp_path):
        """``truncate`` / ``utime`` / ``chmod`` on a file under the home, and a
        hard link or symlink CREATED under it. None was wrapped until
        2026-12-13, although the guard's docstring already said "a mutating
        ``os`` call"."""
        home = _stand_in_home(tmp_path)
        victim = home / "cache" / "bars.csv"
        victim.parent.mkdir()
        victim.write_bytes(b"x" * 16)
        before = victim.stat()
        outside = tmp_path / "target.csv"
        outside.write_bytes(b"t")
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            for refused in (
                lambda: os.truncate(victim, 0),
                lambda: os.utime(victim, (0, 0)),
                lambda: os.chmod(victim, 0o600),
                lambda: os.link(outside, home / "cache" / "hard.csv"),
                lambda: os.symlink(outside, home / "cache" / "soft.csv"),
                # The TARGET under the home, the link outside it: refused too —
                # either side of the call may name the home.
                lambda: os.symlink(home / "cache" / "bars.csv", tmp_path / "alias.csv"),
            ):
                with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                    refused()
            after = victim.stat()
            assert (after.st_size, after.st_mtime, after.st_mode) == (
                before.st_size, before.st_mtime, before.st_mode,
            )
            assert not (home / "cache" / "hard.csv").exists()
            assert not (home / "cache" / "soft.csv").exists()
            assert not (tmp_path / "alias.csv").is_symlink()
            assert len(guard.attempts) == 6
        finally:
            patcher.undo()
        assert _hermetic_data_home.attempts == []

    def test_other_spellings_of_the_home_are_refused(
        self, _hermetic_data_home, tmp_path, monkeypatch
    ):
        """A relative path after ``os.chdir`` into the home on every platform;
        the upper-cased spelling and the ``\\?\\`` prefix on Windows. Until
        2026-12-13 a case-sensitive substring (``".yialpha" in text``) let all
        three through to the file system."""
        home = _stand_in_home(tmp_path)
        guard = type(_hermetic_data_home)(home)
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        expected = 2
        try:
            if sys.platform == "win32":
                expected += 2
                _swallow(lambda: (Path(str(home).upper()) / "upper.db").write_text("u"))
                def write_prefixed():
                    with open(f"\\\\?\\{home / 'prefixed.db'}", "w") as handle:
                        handle.write("p")

                _swallow(write_prefixed)
            monkeypatch.chdir(home)
            _swallow(lambda: (Path("ledger") / "relative.db").write_text("r"))
            _swallow(lambda: os.mkdir("made_by_relative"))
        finally:
            monkeypatch.chdir(tmp_path)
            patcher.undo()
        assert not (home / "upper.db").exists()
        assert not (home / "prefixed.db").exists()
        assert not (home / "ledger").exists()
        assert len(guard.attempts) == expected, guard.attempts
        assert _hermetic_data_home.attempts == []
