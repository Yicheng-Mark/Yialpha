"""Round-18 tests for the command-line entry points and their helpers.

Each test pins a behaviour the round-18 entry-point audit found missing: the
crash reason that reaches run_robust's summary row, the summary's paths
relative to the run's results root, the own-tree bootstrap of three scripts,
the future-date refusal shared by every parent of an analysis subprocess, the
market gate's venue-shape base and Windows device names, the interactive
CLI's save path and data-quality section, the accuracy report's treatment of
degraded runs, and the bounded run-lock wait.

Hermetic: no network, no LLM call, no analysis subprocess, no sleeping. The
scripts are loaded with ``spec_from_file_location`` and driven with scripted
children and a fake clock; every file goes under ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import shutil
import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from yialpha import accuracy
from yialpha.batch import locks, runner as batch_runner
from yialpha.batch.runner import BatchInputError, prepare_batch_run
from yialpha.cli import utils as cli_utils
from yialpha.dataflows import symbol_utils
from yialpha.dataflows.errors import UnsupportedMarketError
from yialpha.dataflows.symbol_utils import require_supported_market

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

#: A canonical date that is in the past for every clock in this file.
_DAY = "2026-07-01"
_FROZEN_TODAY = date(2026, 7, 1)

_WARN = "⚠️"
_OK = "✅"
_FAIL = "❌"


# --------------------------------------------------------------------------- #
# Loading a script / driving it
# --------------------------------------------------------------------------- #
def _load(name: str, path: Path, on_executed=None):
    """Load ``path`` as an isolated module (``__main__`` never fires).

    ``sys.path`` is handed back as it was found: the scripts insert their own
    directory (for ``_bootstrap``) and their project root. ``on_executed`` sees
    ``sys.path`` as the module left it.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
        if on_executed is not None:
            on_executed(list(sys.path))
    finally:
        sys.path[:] = saved
    return mod


def _argv(monkeypatch, program: str, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", [program, *argv])


def _parse_robust(rr, monkeypatch, *argv: str):
    _argv(monkeypatch, "run_robust.py", ["--tickers", "AAPL", "--date", _DAY, *argv])
    return rr._parse_args()


def _row(ticker, status, attempts, detail) -> str:
    """One summary row: 10-wide ticker, glyph, 4-wide attempt count, detail."""
    return ticker.ljust(10) + " " + status.ljust(6) + " " + str(attempts).rjust(4) + "  " + str(detail)


class _Clock:
    """Replaces ``time.time`` / ``time.sleep`` in the loaded script: no real waiting."""

    def __init__(self, start=1_000.0):
        self.now = start

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += float(seconds)


class _Child:
    """``Popen`` stand-in: ``poll()`` exits with ``code`` (after ``stage.on_poll``)."""

    def __init__(self, stage, code):
        self.stage = stage
        self.code = code
        self.pid = 4242
        self.returncode = None

    def poll(self):
        if self.stage.on_poll is not None:
            self.code = self.stage.on_poll(self)
        self.returncode = self.code
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = 1


@pytest.fixture
def rr(monkeypatch):
    """A fresh ``run_robust.py``: its module-level abort flag and registry start clean."""
    monkeypatch.delenv("YIALPHA_ROBUST_CHILD_SCRIPT", raising=False)
    return _load("r18_run_robust", SCRIPTS_DIR / "run_robust.py")


@pytest.fixture
def run(rr, monkeypatch, tmp_path):
    """``_run_one_ticker`` over scripted children; nothing is spawned.

    ``codes[n]`` is attempt n's exit code (the last one repeats), ``on_poll``
    may append to the child's log as the child's own output. The results root
    is ``tmp_path/results``; a successful attempt "finds" a report elsewhere.
    """
    stage = SimpleNamespace(
        codes=[0], on_poll=None, spawns=[], clock=_Clock(),
        states_root=tmp_path / "results",
        report=tmp_path / "elsewhere" / "reports" / "AAPL_20260701_120000" / "complete_report.md",
        sentinels=0,
    )
    monkeypatch.setattr(rr, "_states_root", lambda: stage.states_root)
    monkeypatch.setattr(rr.time, "time", stage.clock.time)
    monkeypatch.setattr(rr.time, "sleep", stage.clock.sleep)

    def popen(cmd, **kwargs):
        record = {"cmd": list(cmd), **kwargs}
        stage.spawns.append(record)
        index = min(len(stage.spawns) - 1, len(stage.codes) - 1)
        record["child"] = _Child(stage, stage.codes[index])
        return record["child"]

    monkeypatch.setattr(rr.subprocess, "Popen", popen)
    monkeypatch.setattr(rr, "_find_new_report", lambda root, ticker, pre: stage.report)
    monkeypatch.setattr(rr, "_core_sentinel_count", lambda root, ticker, day: stage.sentinels)
    stage.opts = _parse_robust(rr, monkeypatch, "--reports-root", str(stage.states_root / "reports"))
    return stage


def _say(child, text: str) -> None:
    """Append ``text`` to the child's log, as the child's own output."""
    log = child.stage.spawns[-1]["stdout"].name
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


# =========================================================================== #
# Task 1 — the reason of a crash reaches the summary
# =========================================================================== #
class TestCrashReason:
    def test_r18_final_attempt_reason_carries_the_childs_last_log_line(self, run, rr, capsys):
        run.codes = [1]
        run.opts.max_attempts = 3

        def on_poll(child):
            _say(child, f"ValueError: crash in attempt {len(run.spawns)}")
            return 1

        run.on_poll = on_poll

        result = rr._run_one_ticker("AAPL", _DAY, run.opts)

        assert result["ok"] is False and result["attempts"] == 3
        # The FINAL attempt's own last line, truncated to the log-line limit.
        assert result["reason"] == "exit 1: ValueError: crash in attempt 3"
        # Every attempt still prints "→ retry" (the per-attempt line is unchanged).
        out = capsys.readouterr().out.splitlines()
        assert [line for line in out if "failed (exit 1" in line] == [
            f"[AAPL] {_WARN} attempt 1 failed (exit 1, wall 0s) → retry",
            f"[AAPL] {_WARN} attempt 2 failed (exit 1, wall 0s) → retry",
            f"[AAPL] {_WARN} attempt 3 failed (exit 1, wall 0s) → retry",
        ]

    def test_r18_only_the_final_attempts_log_is_read(self, run, rr):
        run.codes = [1, 1]
        run.opts.max_attempts = 2

        def on_poll(child):
            if len(run.spawns) == 1:  # the first attempt prints, the final one does not
                _say(child, "OSError: the first attempt's error")
            return 1

        run.on_poll = on_poll

        result = rr._run_one_ticker("AAPL", _DAY, run.opts)

        assert result["reason"] == "exit 1: see log"

    def test_r18_earlier_attempts_keep_the_bare_exit_code(self, run, rr, monkeypatch):
        run.codes = [1]
        run.opts.max_attempts = 3
        reads: list[str] = []
        monkeypatch.setattr(
            rr, "_last_log_line", lambda path, limit=200: reads.append(path.name) or "boom"
        )

        result = rr._run_one_ticker("AAPL", _DAY, run.opts)

        # Only the final attempt reads the child's log; the earlier two kept "exit 1".
        assert len(reads) == 1 and reads[0].endswith("_a3.log")
        assert result["reason"] == "exit 1: boom"

    def test_r18_last_log_line_skips_the_orchestrators_own_header(self, rr, tmp_path):
        log = tmp_path / "robust_AAPL_a1.log"
        header = (
            "$ python scripts/run_batch.py --tickers AAPL\n"
            "# cwd=/checkout per_ticker_timeout=1800.0s stall_timeout=0.0s\n"
        )
        log.write_text(header, encoding="utf-8")

        # A child that printed nothing: the header is not "the error".
        assert rr._last_log_line(log) == ""
        log.write_text(
            header + "Traceback (most recent call last):\n  File \"x\", line 1\nValueError: boom\n\n",
            encoding="utf-8",
        )
        assert rr._last_log_line(log) == "ValueError: boom"
        assert rr._last_log_line(log, limit=8) == "ValueErr"
        assert rr._last_log_line(tmp_path / "never-written.log") == ""


# =========================================================================== #
# Task 2 — summary paths relative to the run's results root
# =========================================================================== #
@pytest.fixture
def summary(rr, monkeypatch, tmp_path):
    """``main()`` with ``_run_one_ticker`` replaced by a table of canned results."""
    stage = SimpleNamespace(root=tmp_path / "results", results={})
    monkeypatch.setattr(rr, "_states_root", lambda: stage.root)
    monkeypatch.setattr(rr, "_run_one_ticker", lambda ticker, day, opts: stage.results[ticker])
    return stage


def _main(rr, monkeypatch, capsys, *argv: str):
    _argv(monkeypatch, "run_robust.py", ["--date", _DAY, *argv])
    code = rr.main()
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _ok(ticker, report, **extra):
    return {"ticker": ticker, "ok": True, "attempts": 1, "reason": "ok (wall 3s)",
            "report_path": report, "log_path": None, **extra}


def _failed(ticker, reason, log, attempts=2, **extra):
    return {"ticker": ticker, "ok": False, "attempts": attempts, "reason": reason,
            "report_path": None, "log_path": log, **extra}


class TestSummaryPaths:
    def test_r18_summary_prints_paths_relative_to_the_results_root(
        self, summary, rr, monkeypatch, capsys
    ):
        root = summary.root
        report = root / "reports" / "AAPL_20260701_120000" / "complete_report.md"
        log = root / "robust" / "robust_NVDA_20260701_120000_a2.log"
        summary.results = {
            "AAPL": _ok("AAPL", report),
            "NVDA": _failed("NVDA", "exit 1: ValueError: boom", log),
        }

        code, out, err = _main(rr, monkeypatch, capsys, "--tickers", "AAPL", "NVDA")

        assert (code, err) == (1, "")
        assert out.splitlines()[-2:] == [
            _row("AAPL", _OK, 1, "reports/AAPL_20260701_120000/complete_report.md"),
            _row("NVDA", _FAIL, 2, "exit 1: ValueError: boom (log=robust/robust_NVDA_20260701_120000_a2.log)"),
        ]
        # Only the printed row changed: the result dicts keep absolute values.
        assert summary.results["AAPL"]["report_path"] == report
        assert summary.results["NVDA"]["log_path"] == log

    def test_r18_paths_outside_the_results_root_stay_absolute(
        self, summary, rr, monkeypatch, capsys, tmp_path
    ):
        elsewhere = tmp_path / "elsewhere"
        report = elsewhere / "AAPL_20260701_120000" / "complete_report.md"
        log = elsewhere / "robust_NVDA_a1.log"
        summary.results = {
            "AAPL": _ok("AAPL", report),
            "NVDA": _failed("NVDA", "exit 2", log, attempts=1),
        }

        code, out, _ = _main(rr, monkeypatch, capsys, "--tickers", "AAPL", "NVDA")

        assert code == 1
        assert out.splitlines()[-2:] == [
            _row("AAPL", _OK, 1, str(report)),
            _row("NVDA", _FAIL, 1, f"exit 2 (log={log})"),
        ]

    def test_r18_reports_root_override_moves_the_results_root(
        self, summary, rr, monkeypatch, capsys, tmp_path
    ):
        """An explicit ``--reports-root`` makes the child write there; the rows
        are relative to THAT root, and a path under the default root is not."""
        alt = tmp_path / "alt"
        alt_report = alt / "reports" / "AAPL_20260701_120000" / "complete_report.md"
        alt_log = alt / "robust" / "robust_NVDA_20260701_120000_a1.log"
        default_report = summary.root / "reports" / "MSFT_20260701_120000" / "complete_report.md"
        summary.results = {
            "AAPL": _ok("AAPL", alt_report),
            "NVDA": _failed("NVDA", "exit 2", alt_log, attempts=1),
            "MSFT": _ok("MSFT", default_report),
        }

        code, out, _ = _main(
            rr, monkeypatch, capsys,
            "--tickers", "AAPL", "NVDA", "MSFT", "--reports-root", str(alt / "reports"),
        )

        assert code == 1
        assert out.splitlines()[-3:] == [
            _row("AAPL", _OK, 1, "reports/AAPL_20260701_120000/complete_report.md"),
            _row("NVDA", _FAIL, 1, "exit 2 (log=robust/robust_NVDA_20260701_120000_a1.log)"),
            _row("MSFT", _OK, 1, str(default_report)),
        ]

    def test_r18_display_path_edges(self, rr, tmp_path):
        root = tmp_path / "results"

        # None keeps its historical spelling (an orchestrator error has no log).
        assert rr._display_path(None, root) == "None"
        # The root itself is not "a path inside the root".
        assert rr._display_path(root, root) == str(root)
        assert rr._display_path(root / "reports" / "a.md", root) == "reports/a.md"
        # A root that cannot even be resolved leaves the text alone.
        assert rr._display_path(root / "b.md", tmp_path / "\0x") == str(root / "b.md")


# =========================================================================== #
# Task 3 — three scripts import their own tree
# =========================================================================== #
@pytest.mark.parametrize("filename", ["run_robust.py", "trade_ticket.py", "smoke_structured_output.py"])
def test_r18_entry_scripts_bootstrap_their_own_tree(tmp_path, filename):
    """A script run from another checkout must import THAT checkout's package.

    The script is loaded from a copy of ``scripts/``; the root the shared
    bootstrap computed has to be the copy's parent (it is ``sys.path[0]`),
    computed by the COPY's ``_bootstrap`` (the real one is cached in
    ``sys.modules`` by earlier loads and would name the real tree).
    """
    checkout = tmp_path / "checkout"
    shutil.copytree(SCRIPTS_DIR, checkout / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    # The real ``_bootstrap`` is cached in ``sys.modules`` by earlier loads (and
    # would name the real tree): take it out for this load only. It is put back
    # by hand, also when there was none before -- the copy's module must not
    # stay behind for whichever test imports ``_bootstrap`` next.
    saved_bootstrap = sys.modules.get("_bootstrap")
    sys.modules.pop("_bootstrap", None)
    seen: dict[str, object] = {}

    def remember(path):
        seen["path"] = list(path)
        seen["bootstrap"] = getattr(sys.modules.get("_bootstrap"), "__file__", None)

    try:
        _load(f"r18_own_tree_{filename}", checkout / "scripts" / filename, on_executed=remember)
    finally:
        sys.modules.pop("_bootstrap", None)
        if saved_bootstrap is not None:
            sys.modules["_bootstrap"] = saved_bootstrap

    root = str(checkout.resolve())
    assert seen["path"][0] == root
    # The script's own directory, inserted for ``import _bootstrap``, sits behind it.
    assert seen["path"][1] == str((checkout / "scripts").resolve())
    assert Path(seen["bootstrap"]).resolve() == (checkout / "scripts" / "_bootstrap.py").resolve()
    assert sys.modules.get("_bootstrap") is saved_bootstrap


# =========================================================================== #
# Task 4 — a future analysis date is refused before anything is started
# =========================================================================== #
@pytest.fixture
def frozen_today(monkeypatch):
    monkeypatch.setattr(cli_utils, "_local_today", lambda: _FROZEN_TODAY)


class TestFutureDate:
    def test_r18_predicate_mirrors_the_web_rule(self, frozen_today):
        assert cli_utils.is_future_analysis_date("2026-07-02")
        assert cli_utils.is_future_analysis_date("2999-12-31")
        # Today itself is allowed, as is any past date.
        assert not cli_utils.is_future_analysis_date("2026-07-01")
        assert not cli_utils.is_future_analysis_date("2026-06-30")
        # The FORMAT stays is_canonical_ymd's business: nothing malformed is "future".
        for malformed in ("2026-7-2", "20260702", "2026-02-30", "yesterday", ""):
            assert not cli_utils.is_future_analysis_date(malformed)
        # An explicit clock (date or datetime) replaces the local one.
        assert cli_utils.is_future_analysis_date("2026-07-02", today=date(2026, 7, 1))
        assert cli_utils.is_future_analysis_date("2026-07-02", today=datetime(2026, 7, 1, 23, 59))
        assert not cli_utils.is_future_analysis_date("2026-07-02", today=date(2026, 7, 2))

    def test_r18_run_robust_refuses_a_future_date_before_any_child(
        self, rr, monkeypatch, capsys, frozen_today
    ):
        started: list[str] = []
        monkeypatch.setattr(rr, "_run_one_ticker", lambda t, d, o: started.append(t))

        _argv(monkeypatch, "run_robust.py", ["--tickers", "AAPL", "--date", "2026-07-02"])

        with pytest.raises(SystemExit) as excinfo:
            rr.main()

        assert excinfo.value.code == 2
        assert cli_utils.FUTURE_DATE_POLICY in capsys.readouterr().err
        assert started == []
        # The same call with today's date gets past the parser.
        assert _parse_robust(rr, monkeypatch, "--date", "2026-07-01").date == "2026-07-01"

    def test_r18_run_batch_refuses_a_future_date_in_the_parser(self, monkeypatch, capsys, frozen_today):
        rb = _load("r18_run_batch", SCRIPTS_DIR / "run_batch.py")
        _argv(monkeypatch, "run_batch.py", ["--tickers", "AAPL", "--date", "2026-07-02"])

        with pytest.raises(SystemExit) as excinfo:
            rb._parse_args()

        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "--date 2026-07-02: analysis date cannot be in the future" in err
        _argv(monkeypatch, "run_batch.py", ["--tickers", "AAPL", "--date", "2026-07-01"])
        assert rb._parse_args().date == "2026-07-01"

    def test_r18_prepare_batch_run_refuses_a_future_date(self, frozen_today):
        with pytest.raises(BatchInputError) as excinfo:
            prepare_batch_run(["AAPL", "MSFT"], "2026-07-02")

        assert str(excinfo.value) == "2026-07-02: analysis date cannot be in the future"
        # Today and yesterday reach the class resolution as before.
        config, resolved = prepare_batch_run(["AAPL", "MSFT"], "2026-07-01")
        assert resolved == "stock" and config["batch_concurrency"] is False


# =========================================================================== #
# Task 5 — the market gate's venue-shape base and the bare quote currencies
# =========================================================================== #
_VENUE_GARBAGE = ["^USDT", "=USDT", "..USDT", ".USDT", "A.USDT", "BTC-.USDT", "BTC..USDT"]
_VENUE_OK = ["BTCUSDT", "BTC-USDT", "ETHUSDC", "AAPLUSD", "1000PEPEUSDT", "1MBABYDOGEUSDT"]


class TestVenueShapeBase:
    @pytest.mark.parametrize("symbol", _VENUE_GARBAGE)
    def test_r18_venue_shape_needs_an_alphanumeric_base(self, symbol):
        assert symbol_utils.is_supported_market(symbol) is False
        with pytest.raises(UnsupportedMarketError) as excinfo:
            require_supported_market(symbol)
        assert symbol in str(excinfo.value)

    @pytest.mark.parametrize("symbol", _VENUE_OK)
    def test_r18_venue_shape_still_admits_real_pairs(self, symbol):
        assert symbol_utils.is_supported_market(symbol) is True
        assert require_supported_market(symbol) == symbol

    def test_r18_venue_base_length_is_bounded_at_20(self):
        assert symbol_utils.is_supported_market("A" * 20 + "USDT") is True
        assert symbol_utils.is_supported_market("A" * 21 + "USDT") is False

    @pytest.mark.parametrize("symbol", ["USDT", "USDC", "usdt"])
    def test_r18_bare_quote_currency_is_refused_and_named(self, symbol):
        assert symbol_utils.is_supported_market(symbol) is False
        with pytest.raises(UnsupportedMarketError) as excinfo:
            require_supported_market(symbol)

        message = str(excinfo.value)
        assert f"{symbol.upper()} is the quote currency of a crypto pair, not a pair" in message

    def test_r18_bare_usd_and_the_dashed_forms_are_left_alone(self):
        assert symbol_utils.is_supported_market("USD") is True
        assert symbol_utils.is_supported_market("ETH-BTC") is True
        assert symbol_utils.is_supported_market("BTC-USD") is True
        assert symbol_utils.is_supported_market("-BTC") is False
        assert require_supported_market("ETH-BTC") == "ETH-BTC"


# =========================================================================== #
# Task 6 — Windows device names cannot be report directories
# =========================================================================== #
_DEVICES = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM9", "LPT1", "LPT9",
    "nul", "Nul", "cOm1", "COM1.TXT", "NUL.USDT",
]


class TestDeviceNames:
    @pytest.mark.parametrize("ticker", _DEVICES)
    def test_r18_gate_refuses_windows_device_names(self, ticker):
        assert symbol_utils.is_reserved_device_name(ticker) is True
        assert symbol_utils.is_supported_market(ticker) is False
        with pytest.raises(UnsupportedMarketError) as excinfo:
            require_supported_market(ticker)
        assert "reserved Windows device name" in str(excinfo.value)

    @pytest.mark.parametrize(
        "ticker", ["3M", "COM10", "COM1X", "LPT0", "NUL-X", "BF-B", "BRK.B", "AUXX"]
    )
    def test_r18_ordinary_tickers_are_not_device_names(self, ticker):
        assert symbol_utils.is_reserved_device_name(ticker) is False

    @pytest.mark.parametrize("ticker", ["BF-B", "BRK.B", "AUXX", "CONX", "NULO", "LPT", "1000PEPEUSDT"])
    def test_r18_supported_tickers_keep_their_verdict(self, ticker):
        assert require_supported_market(ticker) == ticker

    def test_r18_batch_frontends_surface_the_refusal(self):
        with pytest.raises(BatchInputError) as excinfo:
            prepare_batch_run(["AAPL", "NUL"], _DAY)
        assert "NUL is a reserved Windows device name" in str(excinfo.value)
        # The interactive prompt's retry loop shows the same reason.
        assert "reserved Windows device name" in cli_utils._ticker_prompt_error("NUL")

    def test_r18_run_robust_exits_2_before_any_child(self, rr, monkeypatch, capsys):
        started: list[str] = []
        monkeypatch.setattr(rr, "_run_one_ticker", lambda t, d, o: started.append(t))

        _argv(monkeypatch, "run_robust.py", ["--tickers", "AAPL", "NUL", "--date", _DAY])

        with pytest.raises(SystemExit) as excinfo:
            rr.main()

        assert excinfo.value.code == 2
        assert "reserved Windows device name" in capsys.readouterr().err
        assert started == []


# =========================================================================== #
# Task 7 — waiting for a run lock is reported and can be bounded
# =========================================================================== #
_LOCK_LOGGER = "yialpha.batch.locks"


class _HeldLock:
    """Stand-in for ``threading.Lock``: ``acquire(timeout=...)`` advances the fake
    clock by the slice and succeeds once the clock reaches ``free_at``."""

    def __init__(self, clock: list[float], free_at: float | None):
        self.clock = clock
        self.free_at = free_at

    def acquire(self, blocking=True, timeout=-1.0):
        self.clock[0] += max(float(timeout), 0.0)
        return self.free_at is not None and self.clock[0] >= self.free_at

    def release(self):
        pass


def _waiting_lock(
    monkeypatch, tmp_path, *, free_at, label="AAPL 2026-07-01", timeout_s=0.0, holder=None
):
    """A labelled ``FileLock`` whose process lock frees at ``free_at`` (fake
    seconds, the clock starts at 1000; ``None`` = never) and no OS lock."""
    clock = [1_000.0]
    monkeypatch.setattr(locks.time, "monotonic", lambda: clock[0])
    path = tmp_path / "results" / ".run_locks" / "AAPL-digest"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = locks.FileLock(path, label=label, timeout_s=timeout_s)
    lock._oslock = None
    lock._plock = _HeldLock(clock, free_at)
    if holder is not None:
        Path(str(path) + ".holder").write_text(holder, encoding="utf-8")
    return lock, clock


class TestRunLockWait:
    def test_r18_wait_is_reported_at_most_once_every_30s(self, monkeypatch, tmp_path, caplog):
        lock, _ = _waiting_lock(
            monkeypatch, tmp_path, free_at=1_100.0, holder="pid=4242 host=box label=other"
        )

        with caplog.at_level(logging.WARNING, logger=_LOCK_LOGGER), lock:
            pass

        messages = [r.getMessage() for r in caplog.records if r.name == _LOCK_LOGGER]
        # 100 s of waiting → warnings at 30, 60 and 90 s, and no fourth one.
        assert len(messages) == 3
        assert all("AAPL 2026-07-01" in m and "pid=4242" in m for m in messages)
        assert "waited 30s" in messages[0]
        assert "waited 60s" in messages[1]
        assert "waited 90s" in messages[2]

    def test_r18_wait_without_a_recorded_holder_says_so(self, monkeypatch, tmp_path, caplog):
        lock, _ = _waiting_lock(monkeypatch, tmp_path, free_at=1_060.0)

        with caplog.at_level(logging.WARNING, logger=_LOCK_LOGGER), lock:
            pass

        messages = [r.getMessage() for r in caplog.records if r.name == _LOCK_LOGGER]
        # Freed at 60 s: the 30 s warning fired, the 60 s one never did (the
        # lock was obtained first).
        assert len(messages) == 1 and "waited 30s" in messages[0]
        assert "holder: not recorded" in messages[0]

    def test_r18_short_wait_is_silent_and_the_holder_file_follows_the_lock(self, monkeypatch, tmp_path, caplog):
        lock, clock = _waiting_lock(monkeypatch, tmp_path, free_at=1_005.0)
        holder = Path(str(lock._path) + ".holder")

        with caplog.at_level(logging.WARNING, logger=_LOCK_LOGGER), lock:
            text = holder.read_text(encoding="utf-8")
            assert f"pid={os.getpid()}" in text and "label=AAPL 2026-07-01" in text

        assert not holder.exists()
        assert [r for r in caplog.records if r.name == _LOCK_LOGGER] == []
        assert clock[0] == 1_005.0  # one poll slice

    def test_r18_unlabelled_lock_keeps_the_historical_blocking_call(
        self, monkeypatch, tmp_path, caplog
    ):
        """A cache / memory-log lock (no label, no bound) is acquired exactly as
        before -- plain blocking calls, no clock, no sidecar, no warning."""
        lock, clock = _waiting_lock(monkeypatch, tmp_path, free_at=None, label=None)
        calls: list[tuple] = []

        class _PlainLock:
            def acquire(self, blocking=True, timeout=-1.0):
                calls.append(("acquire", blocking, timeout))
                return True

            def release(self):
                calls.append(("release",))

        lock._plock = _PlainLock()

        with caplog.at_level(logging.WARNING, logger=_LOCK_LOGGER), lock:
            assert not Path(str(lock._path) + ".holder").exists()

        assert calls == [("acquire", True, -1.0), ("release",)]
        assert [r for r in caplog.records if r.name == _LOCK_LOGGER] == []
        assert clock[0] == 1_000.0  # the wait was never polled

    def test_r18_bounded_wait_raises_a_typed_error_naming_label_and_seconds(self, monkeypatch, tmp_path):
        lock, clock = _waiting_lock(
            monkeypatch, tmp_path, free_at=None, timeout_s=12.0, holder="pid=9 host=h"
        )

        with pytest.raises(locks.RunLockTimeoutError) as excinfo, lock:
            pass

        message = str(excinfo.value)
        assert "AAPL 2026-07-01" in message and "within 12s" in message and "waited 12s" in message
        assert "pid=9 host=h" in message
        assert isinstance(excinfo.value, TimeoutError)
        assert clock[0] == 1_012.0

    def test_r18_bound_inside_one_slice_and_nan_bound(self, monkeypatch, tmp_path):
        lock, clock = _waiting_lock(monkeypatch, tmp_path, free_at=None, timeout_s=0.5)
        with pytest.raises(locks.RunLockTimeoutError), lock:
            pass
        assert clock[0] == 1_000.5

        lock, clock = _waiting_lock(monkeypatch, tmp_path, free_at=1_010.0, timeout_s=float("nan"))
        with lock:  # NaN is not a bound: the wait is unbounded
            pass
        assert clock[0] == 1_010.0

    def test_r18_an_os_lock_timeout_hands_the_process_lock_back(self, monkeypatch, tmp_path):
        """The process lock WAS obtained when the OS lock timed out: it must be
        released on the way out, or every later thread queuing on this path
        would deadlock. The slices never run past the deadline."""
        lock, clock = _waiting_lock(monkeypatch, tmp_path, free_at=0, timeout_s=6.0)

        class _NeverOsLock:
            def __init__(self):
                self.timeouts: list[float] = []

            def acquire(self, timeout=None):
                self.timeouts.append(timeout)
                clock[0] += timeout
                raise locks._OSLockTimeout("held by another process")

        lock._oslock = _NeverOsLock()
        released: list[float] = []
        lock._plock.release = lambda: released.append(clock[0])

        with pytest.raises(locks.RunLockTimeoutError) as excinfo, lock:
            pass

        # The process lock cost one 5 s slice; the OS lock gets only what is
        # left of the 6 s bound.
        assert lock._oslock.timeouts == [1.0]
        assert "waited 6s" in str(excinfo.value)
        assert released == [1_006.0]

    def test_r18_timeout_env_is_opt_in_and_bad_values_fall_back_to_zero(self, monkeypatch, caplog):
        monkeypatch.setattr(locks, "_WARNED_BAD_VALUES", set())
        monkeypatch.delenv("YIALPHA_RUN_LOCK_TIMEOUT_S", raising=False)
        assert locks.run_lock_timeout_s() == 0.0
        monkeypatch.setenv("YIALPHA_RUN_LOCK_TIMEOUT_S", "30")
        assert locks.run_lock_timeout_s() == 30.0
        monkeypatch.setenv("YIALPHA_RUN_LOCK_TIMEOUT_S", " 2.5 ")
        assert locks.run_lock_timeout_s() == 2.5

        for bad in ("-5", "soon", "nan", "inf", ""):
            monkeypatch.setenv("YIALPHA_RUN_LOCK_TIMEOUT_S", bad)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger=_LOCK_LOGGER):
                assert locks.run_lock_timeout_s() == 0.0
                assert locks.run_lock_timeout_s() == 0.0
            warnings = [r.getMessage() for r in caplog.records if r.name == _LOCK_LOGGER]
            # Empty is the default (no warning); anything else is warned about once.
            assert len(warnings) == (0 if bad == "" else 1)
            if warnings:
                assert f"{locks.RUN_LOCK_TIMEOUT_ENV}={bad!r}" in warnings[0]


class _ExplodingLock:
    """A ``FileLock`` whose acquisition fails with ``error``."""

    def __init__(self, error):
        self.error = error

    def __enter__(self):
        raise self.error

    def __exit__(self, *exc):
        return False


class TestRunLockTimeoutInTheBatch:
    @pytest.mark.parametrize("concurrent", [False, True])
    def test_r18_batch_records_a_lock_timeout_as_a_ticker_failure(
        self, tmp_path, monkeypatch, concurrent
    ):
        from yialpha import default_config

        config = dict(default_config.DEFAULT_CONFIG)
        config["results_dir"] = str(tmp_path / "results")
        config["data_cache_dir"] = str(tmp_path / "cache")
        config["batch_concurrency"] = concurrent
        ran: list[str] = []

        class _Graph:
            def __init__(self, cfg):
                self.config = cfg

            def propagate(self, ticker, date, asset_type="stock"):
                ran.append(ticker)
                return {"final_trade_decision": "x"}, None

            def save_reports(self, state, ticker):
                return tmp_path / ticker

        made: list[tuple[str | None, float]] = []

        def exploding(path, *, label=None, timeout_s=0.0):
            made.append((label, timeout_s))
            return _ExplodingLock(
                locks.RunLockTimeoutError(
                    f"run lock for {label} ({path}) was not obtained within "
                    f"{timeout_s:g}s (waited {timeout_s:g}s; holder: not recorded)"
                )
            )

        monkeypatch.setattr(batch_runner, "FileLock", exploding)
        monkeypatch.setenv("YIALPHA_RUN_LOCK_TIMEOUT_S", "3")

        with batch_runner.BatchRunner(
            config, workers=2, graph_factory=_Graph, progress=False
        ) as runner:
            results = runner.run(["AAPL", "MSFT"], _DAY, asset_type="stock")

        assert [r["ticker"] for r in results] == ["AAPL", "MSFT"]
        assert all(isinstance(r["error"], locks.RunLockTimeoutError) for r in results)
        assert all(r["report_path"] is None and r["state"] is None for r in results)
        assert ran == []  # nothing ran without the lock
        # Every run lock is labelled with what it guards and bounded by the env value.
        assert {label for label, _ in made} == {"AAPL 2026-07-01", "MSFT 2026-07-01"}
        assert {timeout for _, timeout in made} == {3.0}
        for row in results:
            assert f"run lock for {row['ticker']} {_DAY}" in str(row["error"])

    def test_r18_default_is_unbounded_and_labelled(self, tmp_path, monkeypatch):
        from yialpha import default_config

        monkeypatch.delenv("YIALPHA_RUN_LOCK_TIMEOUT_S", raising=False)
        config = dict(default_config.DEFAULT_CONFIG)
        config["results_dir"] = str(tmp_path / "results")
        config["data_cache_dir"] = str(tmp_path / "same" / "root")
        made: list[tuple[str | None, float]] = []
        real_lock = locks.FileLock

        def recording(path, *, label=None, timeout_s=0.0):
            made.append((label, timeout_s))
            return real_lock(path, label=label, timeout_s=timeout_s)

        monkeypatch.setattr(batch_runner, "FileLock", recording)

        with batch_runner.serialized_run(config, "AAPL", _DAY, "stock"):
            holders = sorted((tmp_path / "results" / ".run_locks").glob("*.holder"))
            assert len(holders) == 1
            assert f"label=AAPL {_DAY}" in holders[0].read_text(encoding="utf-8")

        assert made == [(f"AAPL {_DAY}", 0.0)] * 2
        assert list((tmp_path / "results" / ".run_locks").glob("*.holder")) == []


# =========================================================================== #
# Task 8 — the interactive CLI saves where the other tools read
# =========================================================================== #
class TestInteractiveSavePath:
    def test_r18_default_report_dir_is_under_the_results_dir(self, tmp_path):
        from yialpha.cli import main as cli_main

        config = {"results_dir": str(tmp_path / "logs")}

        path = cli_main._default_report_dir(config, "AAPL")

        assert path.parent == tmp_path / "logs" / "reports"
        assert re.fullmatch(r"AAPL_\d{8}_\d{6}", path.name)

    @staticmethod
    def _answer(monkeypatch, cli_main, replies):
        """``typer.prompt`` answered from ``replies``; records each default offered."""
        shown: dict[str, object] = {}
        replies = iter(replies)

        def fake_prompt(text, default=None, **kwargs):
            shown[text] = default
            reply = next(replies)
            return default if reply == "" else reply  # Enter hands back the default

        monkeypatch.setattr(cli_main.typer, "prompt", fake_prompt)

        class _Console:
            def print(self, *args, **kwargs):
                return None

        monkeypatch.setattr(cli_main, "console", _Console())
        return shown

    def test_r18_save_prompt_defaults_to_the_shared_reports_tree(self, tmp_path, monkeypatch):
        from yialpha.cli import main as cli_main

        # The launch directory is NOT where the report goes any more.
        monkeypatch.chdir(tmp_path)
        config = {"results_dir": str(tmp_path / "logs")}
        shown = self._answer(monkeypatch, cli_main, ["", ""])  # Enter, Enter
        saved: list[tuple[str, Path]] = []
        monkeypatch.setattr(
            cli_main, "save_report_to_disk",
            lambda state, ticker, path: saved.append((ticker, path)) or Path(path) / "complete_report.md",
        )

        cli_main._prompt_save_report({"final_trade_decision": "x"}, "AAPL", config)

        default = Path(shown["Save path (press Enter for default)"])
        assert default.parent == tmp_path / "logs" / "reports"
        assert re.fullmatch(r"AAPL_\d{8}_\d{6}", default.name)
        assert saved == [("AAPL", default)]

    def test_r18_typed_path_still_overrides_and_no_saves_nothing(self, tmp_path, monkeypatch):
        from yialpha.cli import main as cli_main

        config = {"results_dir": str(tmp_path / "logs")}
        saved: list[Path] = []
        monkeypatch.setattr(
            cli_main, "save_report_to_disk",
            lambda state, ticker, path: saved.append(Path(path)) or Path(path) / "complete_report.md",
        )
        custom = tmp_path / "custom" / "run"
        self._answer(monkeypatch, cli_main, ["", str(custom)])
        cli_main._prompt_save_report({}, "AAPL", config)
        assert saved == [custom]

        self._answer(monkeypatch, cli_main, ["n"])
        cli_main._prompt_save_report({}, "AAPL", config)
        assert saved == [custom]  # declined: nothing more was written

    def test_r18_run_analysis_saves_through_the_prompt_helper(self):
        import inspect

        from yialpha.cli import main as cli_main

        src = inspect.getsource(cli_main.run_analysis)
        assert '_prompt_save_report(final_state, selections["ticker"], config)' in src
        assert "Path.cwd()" not in src


# =========================================================================== #
# Task 9 — the interactive screen shows the run's data quality
# =========================================================================== #
_CLEAN_QUALITY = {"core_sentinel_count": 0, "optional_sentinel_count": 0,
                  "stale_cache_count": 0, "sentinels": []}
_DEGRADED_QUALITY = {"core_sentinel_count": 2, "optional_sentinel_count": 0,
                     "stale_cache_count": 0, "sentinels": []}


def _screen(monkeypatch, state) -> list[str]:
    """Every markdown block ``display_complete_report`` prints, in order."""
    from yialpha.cli import main as cli_main

    rendered: list[str] = []

    class _Console:
        def print(self, *args, **kwargs):
            return None

    monkeypatch.setattr(cli_main, "console", _Console())
    monkeypatch.setattr(cli_main, "Markdown", lambda value: rendered.append(value) or value)
    cli_main.display_complete_report(state)
    return rendered


class TestDataQualityOnScreen:
    def test_r18_degraded_run_shows_the_data_quality_section_before_the_decision(self, monkeypatch):
        from yialpha.reporting import _render_data_quality

        state = {
            "market_report": "market text",
            "final_trade_decision": "PM decision",
            "data_quality": dict(_DEGRADED_QUALITY),
        }

        rendered = _screen(monkeypatch, state)

        # The same text complete_report.md carries, right before the decision.
        assert rendered == [
            "market text",
            _render_data_quality(_DEGRADED_QUALITY),
            "PM decision",
        ]
        assert "DEGRADED RUN" in rendered[1]

    def test_r18_clean_run_and_a_state_without_the_block_print_nothing_extra(self, monkeypatch):
        assert _screen(
            monkeypatch, {"final_trade_decision": "PM", "data_quality": dict(_CLEAN_QUALITY)}
        ) == ["PM"]
        assert _screen(monkeypatch, {"final_trade_decision": "PM"}) == ["PM"]


# =========================================================================== #
# Task 10 — the accuracy report does not score degraded runs as clean ones
# =========================================================================== #
def _log(root: Path, ticker: str, day: str, rating: str, *, core=None, block=True) -> None:
    d = root / ticker / "YiAlphaStrategy_logs"
    d.mkdir(parents=True, exist_ok=True)
    entry = {
        "company_of_interest": ticker,
        "trade_date": day,
        "pm_rating": f"Rating: {rating}",
        "final_trade_decision": f"**Rating**: {rating}",
        "asset_type": "stock",
    }
    if block:
        entry["data_quality"] = {"core_sentinel_count": core, "sentinels": []}
    (d / f"full_states_log_{day}.json").write_text(json.dumps(entry), encoding="utf-8")


def _record(ticker, day, rating, core):
    return accuracy.DecisionRecord(
        ticker, day, rating, "stock", None, "legacy", "inferred", "p", core
    )


def _series(closes):
    idx = pd.bdate_range("2026-01-05", periods=len(closes))
    s = pd.Series(closes, index=idx, dtype=float)
    s.index = s.index.date
    return s


class TestAccuracyDegraded:
    def test_r18_scan_carries_the_core_sentinel_count(self, tmp_path):
        _log(tmp_path, "AAPL", "2026-01-05", "Buy", core=3)
        _log(tmp_path, "MSFT", "2026-01-05", "Buy", core=0)
        _log(tmp_path, "NVDA", "2026-01-05", "Buy", block=False)  # an older log
        _log(tmp_path, "TSLA", "2026-01-05", "Buy", core="2")  # malformed
        _log(tmp_path, "INTC", "2026-01-05", "Buy", core=False)

        by_ticker = {r.ticker: r for r in accuracy.scan_history(tmp_path)}

        assert by_ticker["AAPL"].core_sentinel_count == 3
        assert by_ticker["MSFT"].core_sentinel_count == 0
        # No count is unknown -- never 0.
        assert by_ticker["NVDA"].core_sentinel_count is None
        assert by_ticker["TSLA"].core_sentinel_count is None
        assert by_ticker["INTC"].core_sentinel_count is None

    def test_r18_report_excludes_degraded_runs_and_states_how_many(self, monkeypatch):
        records = [
            _record("AAPL", "2026-01-05", "Buy", 0),
            _record("AAPL", "2026-01-06", "Sell", 0),
            _record("MSFT", "2026-01-05", "Hold", None),  # older log: unknown, scored
            _record("AAPL", "2026-01-07", "Buy", 4),
            _record("NVDA", "2026-01-05", "Sell", 1),
        ]
        fetched: list[str] = []

        def fake_forward(record, holding_days=5):
            fetched.append(record.ticker)
            return {"raw_return": 0.10 if record.rating == "Buy" else -0.05}

        monkeypatch.setattr(accuracy, "forward_outcome", fake_forward)

        report = accuracy.build_accuracy_report(records, holding_days=5)

        assert report["excluded_degraded"] == 2 and report["degraded_scored"] == 0
        assert report["include_degraded"] is False
        assert report["total_runs"] == 5
        assert report["scored"] == 3 and report["pending"] == 0
        # Buy +10% (hit), Sell -5% (hit); the Hold keeps its opportunity-cost view.
        assert report["direction"] == {"n": 2, "hits": 2, "hit_rate": 1.0}
        assert report["hold_n"] == 1
        assert report["hold_mean_return"] == pytest.approx(-0.05)
        # An excluded run costs no forward fetch.
        assert sorted(fetched) == ["AAPL", "AAPL", "MSFT"]
        # Each rating / ticker states how many runs it lost.
        assert report["by_rating"]["Buy"]["excluded_degraded"] == 1
        assert report["by_rating"]["Buy"]["n"] == 1
        assert report["by_ticker"]["NVDA"] == {
            "n": 0, "mean_return": None, "directional_n": 0, "hits": 0,
            "hit_rate": None, "excluded_degraded": 1,
        }
        excluded = [r for r in report["records"] if r["outcome"] == "excluded_degraded"]
        assert sorted(r["ticker"] for r in excluded) == ["AAPL", "NVDA"]
        assert all(r["forward_return"] is None for r in excluded)
        assert [r["core_sentinel_count"] for r in excluded] == [4, 1]

        md = accuracy.render_markdown(report)
        assert "degraded 2" in md
        assert "| Rating | n | mean fwd ret | directional n | hit rate | degraded excl. |" in md
        assert "| Ticker | n | directional n | hit rate | mean fwd ret | degraded excl. |" in md
        assert "| Buy | 1 | +10.00% | 1 | 100.0% | 1 |" in md
        assert "| NVDA | 0 | 0 | — | — | 1 |" in md

    def test_r18_include_degraded_scores_them_again(self, monkeypatch):
        records = [
            _record("AAPL", "2026-01-05", "Buy", 0),
            _record("MSFT", "2026-01-05", "Hold", None),
            _record("AAPL", "2026-01-07", "Buy", 4),
            _record("NVDA", "2026-01-05", "Sell", 1),
        ]
        monkeypatch.setattr(
            accuracy, "forward_outcome",
            lambda record, holding_days=5: {"raw_return": 0.10 if record.rating == "Buy" else -0.05},
        )

        report = accuracy.build_accuracy_report(records, holding_days=5, include_degraded=True)

        assert report["excluded_degraded"] == 0 and report["degraded_scored"] == 2
        assert report["include_degraded"] is True
        assert report["scored"] == 4
        assert report["direction"] == {"n": 3, "hits": 3, "hit_rate": 1.0}
        assert report["by_rating"]["Buy"] == {
            "n": 2, "mean_return": pytest.approx(0.10), "directional_n": 2,
            "hits": 2, "hit_rate": 1.0, "excluded_degraded": 0,
        }
        assert "excluded_degraded" not in [r["outcome"] for r in report["records"]]
        md = accuracy.render_markdown(report)
        assert "degraded 2 scored (--include-degraded)" in md
        assert "degraded excl." not in md

    def test_r18_clean_history_keeps_the_report_shape(self, monkeypatch):
        records = [_record("AAPL", "2026-01-05", "Buy", 0), _record("MSFT", "2026-01-05", "Buy", None)]
        monkeypatch.setattr(accuracy, "forward_outcome", lambda record, holding_days=5: None)

        report = accuracy.build_accuracy_report(records, holding_days=5)

        # Pending logic unchanged; nothing excluded, no extra column.
        assert report["pending"] == 2 and report["scored"] == 0
        assert report["excluded_degraded"] == 0
        assert "degraded" not in accuracy.render_markdown(report)

    def test_r18_verify_history_and_the_cli_flag(self, tmp_path, monkeypatch):
        from yialpha.cli import main as cli_main

        _log(tmp_path, "AAPL", "2026-01-05", "Buy", core=0)
        _log(tmp_path, "NVDA", "2026-01-05", "Buy", core=2)
        monkeypatch.setattr(
            accuracy, "_dated_close", lambda *a, **k: _series([100, 101, 102, 103, 104, 110])
        )

        report, json_path, md_path = accuracy.verify_history(tmp_path, holding_days=5)

        assert report["excluded_degraded"] == 1 and report["scored"] == 1
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["excluded_degraded"] == 1
        assert sorted(r["core_sentinel_count"] for r in loaded["records"]) == [0, 2]
        assert "degraded 1" in md_path.read_text(encoding="utf-8")

        again, _, _ = accuracy.verify_history(tmp_path, holding_days=5, include_degraded=True)
        assert again["excluded_degraded"] == 0 and again["scored"] == 2

        # `yialpha verify-history --include-degraded` hands the flag through.
        calls = []

        def fake_verify(results_dir, holding_days=5, include_degraded=False):
            calls.append((results_dir, holding_days, include_degraded))
            return (
                {
                    **again, "total_runs": 2, "scored": 2, "pending": 0,
                    # a report that left runs out, unless the flag was given
                    "excluded_degraded": 0 if include_degraded else 2,
                },
                json_path, md_path,
            )

        monkeypatch.setattr(accuracy, "verify_history", fake_verify)
        shown: list[str] = []

        class _Console:
            def print(self, text, *args, **kwargs):
                shown.append(text)

        monkeypatch.setattr(cli_main, "console", _Console())
        cli_main.verify_history_cmd(holding_days=5, results_dir="", include_degraded=True)

        assert calls == [(None, 5, True)]
        cli_main.verify_history_cmd(holding_days=5, results_dir="", include_degraded=False)
        assert calls[-1] == (None, 5, False)
        excluded_runs = [text for text in shown if "2 degraded (excluded" in text]
        assert len(excluded_runs) == 1  # only the report that left runs out says so

    def test_r18_verify_history_flag_through_the_real_command(self, monkeypatch, tmp_path):
        from typer.testing import CliRunner

        from yialpha.cli import main as cli_main

        calls = []

        def fake_verify(results_dir, holding_days=5, include_degraded=False):
            calls.append((results_dir, holding_days, include_degraded))
            return (
                {"direction": {"hit_rate": None, "hits": 0, "n": 0}, "holding_days": 5,
                 "total_runs": 0, "scored": 0, "pending": 0, "excluded_degraded": 0},
                tmp_path / "accuracy_report.json", tmp_path / "accuracy_report.md",
            )

        monkeypatch.setattr(accuracy, "verify_history", fake_verify)
        monkeypatch.setenv("COLUMNS", "400")
        runner = CliRunner()
        base = ["verify-history", "--results-dir", str(tmp_path)]

        assert runner.invoke(cli_main.app, base).exit_code == 0
        assert runner.invoke(cli_main.app, [*base, "--include-degraded"]).exit_code == 0

        assert calls == [(str(tmp_path), 5, False), (str(tmp_path), 5, True)]
