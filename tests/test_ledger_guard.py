"""The suite's ledger guard (``tests/conftest.py::LedgerGuard``) is itself tested.

The guard is the only thing standing between "isolated" and "green while the
suite appends rows to the developer's real ledger", so each way around it that
this suite actually fell into gets a test. Opens go through the API a caller
would really use (``get_connection``, ``register_run``, the registry writer),
never by poking the patched name — with one exception: ``_connect`` itself,
because tests call it directly too.

The guard class is taken from the autouse fixture's own instance rather than
imported from ``conftest``: pytest's module name for a conftest file depends on
the import mode, and a second copy of the module would mean a second,
different ``LedgerAccessError``.
"""
from __future__ import annotations

import contextlib
import gc
import os
import re
import sqlite3
import sys
import threading

import pytest

import yialpha.default_config as default_config
from yialpha.dataflows import binance as bn
from yialpha.dataflows.config import set_config
from yialpha.ledger import sqlite as ledger_sqlite
from yialpha.ledger.evidence import register_run

_GUARD_MESSAGE = "outside pytest's tmp dir"
_STRAY = "ledger-guard-must-not-be-created.db"
# One fake exchangeInfo row — the shape the leaking warmer tests persisted.
_FAKE_ROW = {
    "symbol": "TSLAUSDT", "quoteAsset": "USDT",
    "underlyingType": "EQUITY", "status": "TRADING",
}


def _outside(tmp_path_factory):
    """A ledger path outside pytest's basetemp.

    It sits in the basetemp's parent directory — pytest's own per-user temp root
    by default — so a refusal that regresses leaves a stray file where pytest
    manages files, never in the developer's data directory.
    """
    return tmp_path_factory.getbasetemp().parent / _STRAY


def _forget_stray(path) -> None:
    """Remove the stray DB a regressed guard leaves behind.

    Its connection may still be open — thread-local, and held by a reference
    cycle — and Windows refuses to unlink an open file, so close it first.
    """
    gc.collect()
    ledger_sqlite.reset_ledger_state_for_test()
    for stray in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
        with contextlib.suppress(OSError):
            stray.unlink(missing_ok=True)


def _conftest_of(guard):
    """The conftest module ``guard``'s class was defined in (not imported by
    name: pytest's module name for a conftest file depends on the import
    mode, and a second copy of the module would mean a second, different
    ``LedgerAccessError``)."""
    return sys.modules[type(guard).__module__]


def _swallow(fn):
    """Call ``fn`` and swallow the guard's error, exactly like a ledger writer
    whose ``except Exception`` only logs would."""
    try:
        fn()
    except RuntimeError as exc:
        assert _GUARD_MESSAGE in str(exc), f"not the guard: {exc!r}"


@pytest.mark.unit
class TestGuardRefusesLedgersOutsideTmp:
    def test_read_write_open_is_refused(self, _hermetic_ledger, tmp_path_factory):
        outside = _outside(tmp_path_factory)
        set_config({"ledger_db_path": str(outside)})
        try:
            with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                ledger_sqlite.get_connection()
            assert not outside.exists()
            [attempt] = _hermetic_ledger.attempts
            assert attempt.startswith(f"open ledger {outside} via ")
            _hermetic_ledger.attempts.clear()  # this test IS the attempt
        finally:
            _forget_stray(outside)

    def test_read_only_open_is_refused(self, _hermetic_ledger, tmp_path_factory):
        """A read is as much a touch as a write: the point is that the test
        never depends on — or lands in — a ledger that is not its own."""
        outside = _outside(tmp_path_factory)
        set_config({"ledger_db_path": str(outside)})
        try:
            with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                ledger_sqlite.get_connection(readonly=True)
            assert not outside.exists()
            assert len(_hermetic_ledger.attempts) == 1
            _hermetic_ledger.attempts.clear()
        finally:
            _forget_stray(outside)

    def test_a_dotted_path_cannot_walk_out_of_the_tmp_dir(
        self, _hermetic_ledger, tmp_path, tmp_path_factory
    ):
        """The check is on where the path RESOLVES, not on how it is spelled."""
        detour = tmp_path / os.path.relpath(_outside(tmp_path_factory), tmp_path)
        assert not detour.resolve().is_relative_to(tmp_path_factory.getbasetemp())
        try:
            with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                ledger_sqlite._connect(str(detour), readonly=False)
            assert not detour.exists()
            assert len(_hermetic_ledger.attempts) == 1
            _hermetic_ledger.attempts.clear()
        finally:
            _forget_stray(detour)

    def test_a_bare_thread_falls_back_to_the_default_ledger_and_is_refused(
        self, _hermetic_ledger, monkeypatch, tmp_path_factory
    ):
        """The leak the guard exists for.

        conftest isolates the ledger in the main thread's context only, and a
        plain ``Thread`` starts with an empty ContextVar context: inside the
        worker ``get_connection()`` resolves DEFAULT_CONFIG's ledger path. The
        default is pointed at pytest's temp root for this test, so a guard that
        regresses writes there and not to the developer's ledger.
        """
        default = _outside(tmp_path_factory)
        monkeypatch.setitem(
            default_config.DEFAULT_CONFIG, "ledger_db_path", str(default)
        )
        refused: list[RuntimeError] = []

        def work():
            try:
                ledger_sqlite.get_connection()
            except RuntimeError as exc:
                refused.append(exc)

        try:
            worker = threading.Thread(target=work)
            worker.start()
            worker.join(timeout=10)
            assert not worker.is_alive()
            [exc] = refused
            assert _GUARD_MESSAGE in str(exc)
            assert not default.exists()
            [attempt] = _hermetic_ledger.attempts
            assert attempt.startswith(f"open ledger {default} via ")
            _hermetic_ledger.attempts.clear()  # this test IS the attempt
        finally:
            _forget_stray(default)

    def test_the_per_test_ledger_is_left_alone(self, _hermetic_ledger):
        """Everything under pytest's basetemp is the suite's own scratch area."""
        set_config({"instrument_registry": True})
        register_run("run-kept", "AAPL", "stock", "equity", "2026-01-10")
        bn._persist_instrument_registry([_FAKE_ROW])
        assert _hermetic_ledger.attempts == []
        _hermetic_ledger.assert_isolated()


@pytest.mark.unit
class TestGuardTeardown:
    def test_a_refusal_the_writer_swallowed_still_fails_the_test(
        self, _hermetic_ledger, tmp_path
    ):
        """A second, independent guard on its own MonkeyPatch, rooted at a
        directory with nothing under it, so it refuses even the per-test ledger.
        The autouse guard around this test stays installed and must record
        nothing (the nested one refuses the call before the outer one is
        reached)."""
        guard = type(_hermetic_ledger)(tmp_path / "nowhere")
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        set_config({"instrument_registry": True})
        try:
            # The real fail-soft writer: _persist_instrument_registry logs and
            # swallows ANY exception, so the test body sees nothing at all.
            bn._persist_instrument_registry([_FAKE_ROW])
            assert len(guard.attempts) == 1, "the attempt must have been recorded"
            with pytest.raises(pytest.fail.Exception, match="1 ledger DB open"):
                guard.assert_isolated()
            # The check is on the record, not on what the body caught.
            guard.attempts.clear()
            guard.assert_isolated()
        finally:
            patcher.undo()
        assert _hermetic_ledger.attempts == []

    def test_record_names_the_call_that_opened_the_ledger(
        self, _hermetic_ledger, tmp_path
    ):
        guard = type(_hermetic_ledger)(tmp_path / "nowhere")
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            _swallow(
                lambda: register_run("run-1", "AAPL", "stock", "equity", "2026-01-10")
            )
        finally:
            patcher.undo()
        [attempt] = guard.attempts
        assert attempt.startswith("open ledger "), attempt
        frames = attempt.split(" via ", 1)[1].split(" <- ")
        # Innermost project frame first: the product function that reached for
        # the file, then the transaction wrapper around it ...
        assert re.fullmatch(
            r"yialpha[\\/]ledger[\\/]sqlite\.py:\d+ get_connection", frames[0]
        ), frames[0]
        assert re.fullmatch(
            r"yialpha[\\/]ledger[\\/]sqlite\.py:\d+ ledger_transaction", frames[1]
        ), frames[1]
        # ... then the ledger API the test called, and the line that called it.
        assert re.fullmatch(
            r"yialpha[\\/]ledger[\\/]evidence\.py:\d+ register_run", frames[2]
        ), frames[2]
        assert frames[3].endswith(" <lambda>"), frames[3]
        # The chain ends at the test itself: pytest / plugin internals are not
        # project frames even when the virtualenv lives INSIDE the repo tree.
        assert frames[-1].endswith("test_record_names_the_call_that_opened_the_ledger"), frames[-1]
        assert not any(
            "site-packages" in frame or "dist-packages" in frame for frame in frames
        ), frames


@pytest.mark.unit
class TestGuardCoversSqliteConnect:
    def test_a_direct_sqlite3_connect_into_the_data_home_is_refused(
        self, _hermetic_ledger, tmp_path, monkeypatch
    ):
        """Until 2026-12-13 the guard sat on ``yialpha.ledger.sqlite._connect``
        alone: a hand-written ``sqlite3.connect`` to a database under the
        developer's data home was seen by no guard, and the database was
        created (SQLite opens the file itself). The guard is re-rooted at a
        stand-in home under ``tmp_path`` for the test."""
        conftest = _conftest_of(_hermetic_ledger)
        stand_in = tmp_path / "home" / ".yialpha"
        (stand_in / "ledger").mkdir(parents=True)
        monkeypatch.setattr(conftest, "_REAL_DATA_HOME", stand_in.resolve())
        target = stand_in / "ledger" / "other.db"

        with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
            sqlite3.connect(target)

        assert not target.exists()
        [attempt] = _hermetic_ledger.attempts
        assert attempt == f"open ledger {target} (sqlite3.connect) via " + attempt.split(" via ", 1)[1]
        assert "test_a_direct_sqlite3_connect_into_the_data_home_is_refused" in attempt
        _hermetic_ledger.attempts.clear()  # this test IS the attempt

    def test_a_raw_database_outside_the_data_home_is_not_the_guards_business(
        self, _hermetic_ledger, tmp_path, monkeypatch
    ):
        """pytest-cov's data file is a SQLite database opened in the working
        directory; refusing every raw connect outside pytest's tmp dir took
        every ``--cov`` run down with an INTERNALERROR (2026-12-13)."""
        conftest = _conftest_of(_hermetic_ledger)
        stand_in = tmp_path / "home" / ".yialpha"
        stand_in.mkdir(parents=True)
        monkeypatch.setattr(conftest, "_REAL_DATA_HOME", stand_in.resolve())
        elsewhere = tmp_path / "elsewhere" / ".coverage.host.1234.random"
        elsewhere.parent.mkdir()

        connection = sqlite3.connect(elsewhere)
        connection.execute("CREATE TABLE t (x INTEGER)")
        connection.close()

        assert elsewhere.is_file()
        assert _hermetic_ledger.attempts == []

    def test_targets_without_a_file_and_bytes_paths_are_allowed(self, _hermetic_ledger, tmp_path):
        """Three shapes the first version of the guard refused or could not
        read: an in-memory database, a ``file:`` URI, and a bytes path."""
        memory = sqlite3.connect(":memory:")
        memory.execute("CREATE TABLE t (x INTEGER)")
        memory.close()
        shared = sqlite3.connect("file::memory:?cache=shared", uri=True)
        shared.close()

        plain = sqlite3.connect(tmp_path / "plain.db")
        plain.close()
        read_only = sqlite3.connect((tmp_path / "plain.db").as_uri() + "?mode=ro", uri=True)
        read_only.close()

        as_bytes = sqlite3.connect(os.fsencode(tmp_path / "bytes.db"))
        as_bytes.close()

        assert (tmp_path / "plain.db").is_file() and (tmp_path / "bytes.db").is_file()
        assert _hermetic_ledger.attempts == []

    def test_a_uri_that_names_a_database_in_the_data_home_is_refused(
        self, _hermetic_ledger, tmp_path, monkeypatch
    ):
        conftest = _conftest_of(_hermetic_ledger)
        stand_in = tmp_path / "home" / ".yialpha"
        (stand_in / "ledger").mkdir(parents=True)
        monkeypatch.setattr(conftest, "_REAL_DATA_HOME", stand_in.resolve())
        target = stand_in / "ledger" / "by_uri.db"

        with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
            sqlite3.connect(target.as_uri() + "?mode=rw", uri=True)

        assert not target.exists()
        _hermetic_ledger.attempts.clear()
