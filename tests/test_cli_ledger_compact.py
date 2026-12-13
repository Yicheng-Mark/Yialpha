"""``yialpha ledger-compact`` (round 18).

Until 2026-12-13 every analysis appended its whole Binance exchangeInfo
payload to the ledger's instrument registry. The registry now writes a row
only when a symbol's row changes, and this command clears what ledgers
collected before that. Pinned here: the default is a dry run, ``--apply``
backs the ledger up before deleting anything, a failed backup deletes
nothing, and a ledger with nothing to do is reported rather than treated as
an error.

Hermetic: conftest points ``ledger_db_path`` at a per-test tmp file, so the
backup lands under pytest's tmp dir as well.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import yialpha.instruments.registry as registry
import yialpha.ledger.sqlite as sqlite_mod
from yialpha.cli.main import app
from yialpha.dataflows.config import set_config
from yialpha.instruments.registry import registry_available_at_values, snapshot_instruments
from yialpha.ledger.sqlite import backup_ledger, ledger_db_path

runner = CliRunner()

_T1 = "2026-03-01T00:00:00+00:00"
_T2 = "2026-04-01T00:00:00+00:00"
_T3 = "2026-05-01T00:00:00+00:00"


@pytest.fixture(autouse=True)
def _wide_console(monkeypatch):
    """Rich wraps at 80 columns without a terminal; keep each line whole."""
    monkeypatch.setenv("COLUMNS", "400")


def _sym(symbol: str = "MUUSDT") -> dict[str, Any]:
    return {
        "symbol": symbol,
        "underlyingType": "EQUITY",
        "status": "TRADING",
        "baseAsset": symbol[:-4],
        "quoteAsset": "USDT",
        "marginAsset": "USDT",
        "onboardDate": 1_770_000_000_000,
        "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.0010"}],
    }


def _legacy_warms(monkeypatch, rows: list[dict[str, Any]], *stamps: str) -> None:
    """Warms the way they behaved before 2026-12-13: append everything."""
    with monkeypatch.context() as patch:
        patch.setattr(registry, "_same_content", lambda left, right: False)
        for stamp in stamps:
            snapshot_instruments(rows, stamp)


def _backups() -> list[Path]:
    return sorted(Path(ledger_db_path()).parent.glob("portfolio.db.pre-compact-*.bak"))


@pytest.mark.unit
def test_default_is_a_dry_run(monkeypatch):
    _legacy_warms(monkeypatch, [_sym()], _T1, _T2)

    result = runner.invoke(app, ["ledger-compact"])

    assert result.exit_code == 0, result.output
    assert "2 rows, 1 of them repeat the row before them" in result.output
    assert "Dry run: nothing was deleted" in result.output
    assert registry_available_at_values("MUUSDT") == [_T1, _T2]
    assert _backups() == []


@pytest.mark.unit
def test_apply_backs_up_then_deletes_only_the_repeats(monkeypatch):
    _legacy_warms(monkeypatch, [_sym(), _sym("BTCUSDT")], _T1, _T2, _T3)

    result = runner.invoke(app, ["ledger-compact", "--apply"])

    assert result.exit_code == 0, result.output
    assert "Deleted 4 rows" in result.output
    (backup,) = _backups()
    assert f"Ledger backup: {backup}" in result.output
    assert registry_available_at_values("MUUSDT") == [_T1]
    assert registry_available_at_values("BTCUSDT") == [_T1]
    # The backup is a complete standalone copy of the ledger as it was.
    conn = sqlite3.connect(f"file:{backup.as_posix()}?mode=ro", uri=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM instrument_snapshots").fetchone()[0] == 6
    finally:
        conn.close()


@pytest.mark.unit
def test_failed_backup_deletes_nothing(monkeypatch):
    _legacy_warms(monkeypatch, [_sym()], _T1, _T2)
    real_connect = sqlite_mod._connect

    def connect_with_a_broken_backup(path: str, *, readonly: bool):
        conn = real_connect(path, readonly=readonly)
        if readonly:  # the backup's source: source.backup(dest) is the copy
            def boom(target, **kwargs):
                raise sqlite3.OperationalError("disk full")

            conn.backup = boom
        return conn

    monkeypatch.setattr(sqlite_mod, "_connect", connect_with_a_broken_backup)

    result = runner.invoke(app, ["ledger-compact", "--apply"])

    assert result.exit_code == 1
    assert "No ledger backup, nothing deleted" in result.output
    assert registry_available_at_values("MUUSDT") == [_T1, _T2]
    assert _backups() == []  # the partial copy was removed


@pytest.mark.unit
def test_nothing_to_compact_makes_no_backup_and_no_dry_run_hint():
    snapshot_instruments([_sym()], _T1)
    snapshot_instruments([_sym()], _T2)  # write-on-change: no repeat

    result = runner.invoke(app, ["ledger-compact", "--apply"])

    assert result.exit_code == 0, result.output
    assert "0 of them repeat" in result.output
    assert "Dry run" not in result.output
    assert _backups() == []


@pytest.mark.unit
def test_missing_ledger_is_reported_not_raised(tmp_path):
    set_config({"ledger_db_path": str(tmp_path / "missing" / "portfolio.db")})

    result = runner.invoke(app, ["ledger-compact", "--apply"])

    assert result.exit_code == 0, result.output
    assert "holds no rows yet" in result.output


@pytest.mark.unit
def test_sqlite_error_exits_1(monkeypatch):
    def boom(*, apply: bool = False):
        return {"applied": False, "error": "disk I/O error"}

    monkeypatch.setattr(registry, "compact_instrument_snapshots", boom)

    result = runner.invoke(app, ["ledger-compact"])

    assert result.exit_code == 1
    assert "Ledger compaction failed: disk I/O error" in result.output


@pytest.mark.unit
def test_backup_ledger_needs_a_ledger(tmp_path):
    set_config({"ledger_db_path": str(tmp_path / "missing" / "portfolio.db")})
    with pytest.raises(FileNotFoundError):
        backup_ledger("pre-compact")
