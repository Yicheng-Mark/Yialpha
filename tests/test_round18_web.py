"""Round 18 — web UI fixes taken from the 2026-12-13 runtime audit (a5_web).

One group of tests per finding; each fails on the code as the audit found it.

* **F1 — the server restarts while an analysis runs.** The batch run lock the
  orphaned ``run_robust`` tree holds in another process keeps
  ``POST /api/analyze`` answering 409; the probe is repeated per request and
  the server returns to normal as soon as the lock is free. The stand-in is a
  second interpreter holding the REAL lock (``serialized_run``).
* **F2 — ``auto`` + a Binance contract symbol** (``NVDAUSDT``) is a 400.
* **F4 — ``proxy_map()`` omits empty values.**
* **F3 — the health row ``proxy variables usable``**, only in the suspicious
  state.
* **F5 — ``.env`` edits** reach the next spawn and the health page; an
  operator-exported value survives.
* **F6 — the reason of a crash** reaches the task's ``error``.
* **F8 / F9 — a launch failure is a JSON 500; every 500 carries the security
  headers.**
* **F11 / F12 / F13 — front end**: the task poll is guarded by a route token,
  ``md()`` tolerates a non-string, counts and the tooltip's series name are
  escaped (pinned on the source, as ``test_web_security.py`` pins its rules).
* **F14 — ``latest_date`` is the run that was written last.**

Hermetic: the stand-in processes are plain ``python -c`` children whose home
and roots are under ``tmp_path``; every network surface of the health checks
is faked; no analysis entry point is started.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from web import health, runner, store
from web.app import _CONTENT_SECURITY_POLICY, app

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parent.parent
_STATIC = _ROOT / "web" / "static"
# A canonical, zero-padded date in the past (what the analyze form submits).
_DAY = "2026-06-10"


@contextlib.contextmanager
def _server(monkeypatch, **client_kwargs):
    """The real app + lifespan with an isolated task registry.

    The test must request ``logs_root``: the store and the run-lock probe read
    it, so nothing here touches the developer's real data home.
    """
    monkeypatch.setattr(runner, "registry", runner.TaskRegistry())
    with TestClient(app, **client_kwargs) as c:
        yield c


@pytest.fixture
def client(monkeypatch, logs_root):
    with _server(monkeypatch) as c:
        yield c


def _recording_spawn(monkeypatch) -> list[tuple]:
    """Replace ``runner.spawn``; returns what the endpoint handed it."""
    seen: list[tuple] = []

    async def fake_spawn(ticker, analysis_date, asset_type, language):
        seen.append((ticker, analysis_date, asset_type, language))
        task_id = f"task-{len(seen)}"
        runner.registry.tasks[task_id] = runner.TaskState(
            task_id=task_id,
            ticker=ticker,
            date=analysis_date,
            asset_type=asset_type,
            started_at=0.0,
            language=language,
        )
        return task_id

    monkeypatch.setattr(runner, "spawn", fake_spawn)
    return seen


# --------------------------------------------------------------------------- #
# F1. The server restarts while an analysis is in flight
# --------------------------------------------------------------------------- #

# The stand-in for "a run the previous server process started": another
# interpreter that holds the REAL batch run lock (serialized_run) until the
# test writes a line to its stdin. It resolves its roots the way run_batch
# does — its own get_config(), from the environment the test hands it.
_LOCK_HOLDER = """
import sys
from yialpha.batch.runner import serialized_run
from yialpha.dataflows.config import get_config

ticker, day = sys.argv[1], sys.argv[2]
with serialized_run(get_config(), ticker, day, "stock"):
    print("held", flush=True)
    sys.stdin.readline()
"""


@pytest.fixture
def hold_run_lock(tmp_path, logs_root, monkeypatch):
    """Start stand-ins that hold the real batch run lock in ANOTHER process."""
    cache_dir = tmp_path / "cache"
    holders: list[subprocess.Popen] = []

    def hold(ticker: str, day: str) -> subprocess.Popen:
        env = {
            **os.environ,
            "HOME": str(tmp_path),
            "USERPROFILE": str(tmp_path),
            "YIALPHA_RESULTS_DIR": str(logs_root),
            "YIALPHA_CACHE_DIR": str(cache_dir),
            "PYTHONUTF8": "1",
        }
        proc = subprocess.Popen(
            [sys.executable, "-c", _LOCK_HOLDER, ticker, day],
            cwd=str(_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        holders.append(proc)
        for line in proc.stdout:
            if line.strip() == "held":
                return proc
        proc.wait(30)
        raise AssertionError(f"the lock holder never took the lock:\n{proc.stderr.read()}")

    yield hold

    for proc in holders:
        if proc.poll() is None:
            proc.kill()
        proc.wait(30)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def test_r18_startup_adopts_a_run_another_process_still_holds(monkeypatch, logs_root, hold_run_lock):
    """F1 (P1), startup half. The lifespan probes BEFORE the registry reset."""
    hold_run_lock("AAPL", _DAY)
    # The real recipe named the lock file <TICKER>-<digest>: the ticker can be
    # read back from the name.
    (lock_file,) = sorted((logs_root / ".run_locks").glob("*.lock"))
    assert lock_file.name.startswith("AAPL-")
    assert runner._ticker_of_lock(lock_file.stem) == "AAPL"
    # The server computes the very same name for a submit of that ticker and
    # date — the recipe is pinned against the real ``serialized_run`` lock —
    # and a different name for any other date.
    assert runner.run_lock_stem("AAPL", _DAY) == lock_file.stem
    assert runner.run_lock_stem("AAPL", "1999-01-01") != lock_file.stem
    with _server(monkeypatch) as c:
        assert runner.registry.orphan_runs == {lock_file.stem: "AAPL"}
        assert c.get("/").status_code == 200  # the rest of the UI is up


def test_r18_submit_is_refused_while_an_orphan_run_is_in_flight_and_accepted_after(
    monkeypatch, logs_root, hold_run_lock
):
    """F1 (P1), request half. The old behaviour freed the single slot at the
    restart and started the SAME ticker + date a second time."""
    seen = _recording_spawn(monkeypatch)
    body = {"ticker": "AAPL", "date": _DAY}
    with _server(monkeypatch) as c:
        assert runner.registry.orphan_runs == {}
        proc = hold_run_lock("AAPL", _DAY)  # a run this server never started

        refused = c.post("/api/analyze", json=body)
        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"] == (
            f"an analysis of AAPL for {_DAY} is already running in another process "
            "— wait for it to finish"
        )
        # The tab of the lost run polls an id this process never knew.
        gone = c.get("/api/tasks/nope")
        assert gone.status_code == 404
        assert gone.json()["detail"] == (
            "unknown task: an analysis of AAPL started in another process is still running"
        )
        assert seen == []

        proc.stdin.write("\n")
        proc.stdin.flush()
        assert proc.wait(30) == 0  # the run ended: its lock is free

        accepted = c.post("/api/analyze", json=body)
        assert accepted.status_code == 200, accepted.text
        assert seen == [("AAPL", _DAY, "auto", "en")]
        assert runner.registry.orphan_runs == {}
        assert c.get("/api/tasks/nope").json() == {"detail": "unknown task"}


def test_r18_another_ticker_runs_next_to_a_run_started_elsewhere(
    monkeypatch, logs_root, hold_run_lock
):
    """Only the run whose lock is held is refused. A different ticker (or the
    same one on another date) is a different run: it was always free to run
    next to a terminal run, and the developer's morning analyses run from a
    terminal while this server is up."""
    seen = _recording_spawn(monkeypatch)
    hold_run_lock("AAPL", _DAY)
    with _server(monkeypatch) as c:
        accepted = c.post("/api/analyze", json={"ticker": "MSFT", "date": _DAY})
        assert accepted.status_code == 200, accepted.text
        assert seen == [("MSFT", _DAY, "auto", "en")]


def test_r18_a_lock_file_nobody_holds_is_not_an_orphan(monkeypatch, logs_root):
    """A crash leaves the file behind with the lock released: not an orphan."""
    lock_dir = logs_root / ".run_locks"
    lock_dir.mkdir(parents=True)
    (lock_dir / "AAPL-0123456789abcdef01234567.lock").write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "registry", runner.TaskRegistry())
    assert runner.refresh_orphan_runs() == {}
    assert runner.registry.orphan_runs == {}


def test_r18_a_held_run_lock_is_reported_with_its_ticker(monkeypatch, logs_root):
    """The probe uses the same OS lock the batch runner takes."""
    from yialpha.batch.locks import FileLock

    monkeypatch.setattr(runner, "registry", runner.TaskRegistry())
    with FileLock(logs_root / ".run_locks" / "MSFT-0123456789abcdef01234567"):
        assert runner.refresh_orphan_runs() == {"MSFT-0123456789abcdef01234567": "MSFT"}
        assert runner.registry.orphan_runs == {"MSFT-0123456789abcdef01234567": "MSFT"}
    assert runner.refresh_orphan_runs() == {}


def test_r18_an_unreadable_lock_name_is_recorded_and_never_matches_a_submit(
    monkeypatch, logs_root
):
    """No digest in the name: recorded without a guess at the ticker, and —
    since no submit computes that name — it holds nothing back."""
    from yialpha.batch.locks import FileLock

    seen = _recording_spawn(monkeypatch)
    with FileLock(logs_root / ".run_locks" / "not-a-run-lock"), _server(monkeypatch) as c:
        assert runner.registry.orphan_runs == {"not-a-run-lock": None}
        assert c.get("/api/tasks/nope").json() == {
            "detail": "unknown task: an analysis started in another process is still running"
        }
        accepted = c.post("/api/analyze", json={"ticker": "MSFT", "date": _DAY})
        assert accepted.status_code == 200, accepted.text
    assert seen == [("MSFT", _DAY, "auto", "en")]


def test_r18_a_probe_that_cannot_list_the_lock_dir_never_reaches_startup(
    monkeypatch, logs_root, caplog
):
    """Unreadable lock directory: a warning, read as "nothing in flight"."""
    lock_dir = logs_root / ".run_locks"
    lock_dir.mkdir(parents=True)
    real_glob = Path.glob

    def unreadable(self, *args, **kwargs):
        if self == lock_dir:
            raise PermissionError(13, "Permission denied")
        return real_glob(self, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", unreadable)
    with caplog.at_level(logging.WARNING, logger="web.runner"), _server(monkeypatch) as c:
        assert c.get("/").status_code == 200
        assert runner.registry.orphan_runs == {}
        assert runner.refresh_orphan_runs() == {}
    assert "run-lock probe" in caplog.text


# --------------------------------------------------------------------------- #
# F2. `auto` cannot resolve a Binance contract symbol
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("typed", "filed_as"),
    [
        ("NVDAUSDT", "NVDAUSDT"),
        ("nvdAusdt", "NVDAUSDT"),
        ("PEPE-USDC", "PEPE-USDC"),
        ("FOO-USDT", "FOO-USDT"),
    ],
)
def test_r18_auto_refuses_a_binance_contract_symbol(client, monkeypatch, typed, filed_as):
    """F2 (P2). Under ``auto`` a tokenized-stock perpetual ran the legacy
    Yahoo track and was judged DEGRADED after three full attempts."""
    seen = _recording_spawn(monkeypatch)
    response = client.post("/api/analyze", json={"ticker": typed, "date": _DAY})
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert (
        f"auto cannot choose between the Binance perpetual and the Binance spot track "
        f"for {filed_as}"
    ) in detail
    assert "crypto_perp" in detail
    assert "crypto_spot" in detail
    assert seen == []


@pytest.mark.parametrize(
    ("typed", "filed_as"),
    [("AAPL", "AAPL"), ("BTC-USD", "BTC-USD"), ("BTCUSD", "BTC-USD"), ("BTCUSDT", "BTC-USD")],
)
def test_r18_auto_still_accepts_equity_and_yahoo_spellings(client, monkeypatch, typed, filed_as):
    seen = _recording_spawn(monkeypatch)
    response = client.post("/api/analyze", json={"ticker": typed, "date": _DAY})
    assert response.status_code == 200, response.text
    assert seen[0][:2] == (filed_as, _DAY)


@pytest.mark.parametrize("asset_type", ["crypto_perp", "crypto_spot"])
def test_r18_an_explicit_venue_choice_is_not_held_back_by_the_auto_gate(
    client, monkeypatch, asset_type
):
    seen = _recording_spawn(monkeypatch)
    response = client.post(
        "/api/analyze", json={"ticker": "NVDAUSDT", "date": _DAY, "asset_type": asset_type}
    )
    assert response.status_code == 200, response.text
    assert (seen[0][0], seen[0][2]) == ("NVDAUSDT", asset_type)


def test_r18_ticker_hint_names_the_two_venue_tracks_in_both_languages():
    i18n = (_STATIC / "i18n.js").read_text(encoding="utf-8")
    hints = re.findall(r'^\s*new_ticker_hint: "(.*)",$', i18n, flags=re.MULTILINE)
    assert len(hints) == 2, hints  # one per language table
    for hint in hints:
        assert "USDT" in hint
        assert "crypto_perp" in hint
        assert "crypto_spot" in hint
        assert "auto" in hint.lower()


# --------------------------------------------------------------------------- #
# F4. proxy_map() must not return empty strings
# --------------------------------------------------------------------------- #


def test_r18_proxy_map_omits_a_variable_exported_as_an_empty_string(monkeypatch):
    """F4 (P2). ``""`` is not a proxy: requests reads ``{"http": ""}`` as an
    explicitly EMPTY proxy and pins a direct route, where the docstring
    promised "an empty dict means no proxy"."""
    from yialpha.dataflows.utils import proxy_map

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "")
    assert proxy_map() == {}
    monkeypatch.setenv("HTTPS_PROXY", "http://s:8080")
    # The empty entry is dropped, the usable one is kept.
    assert proxy_map() == {"https": "http://s:8080"}
    assert 'an empty dict means "no proxy"' in (proxy_map.__doc__ or "")


# --------------------------------------------------------------------------- #
# F3. Health: a proxy variable exported as an empty string
# --------------------------------------------------------------------------- #

_ROW = "proxy variables usable"
_HINT = (
    "a proxy variable is exported as an empty string; .env cannot override it "
    "— unset it or export a URL"
)


def _stub_health_probes(monkeypatch):
    """Fake every network surface of run_health(); leave the proxy variables unset."""
    import httpx

    import yialpha.monitoring.preflight as preflight

    # Outside the OpenAI-compatible registry: the provider row is vacuous.
    monkeypatch.setenv("YIALPHA_LLM_PROVIDER", "r18-unregistered-provider")
    for name in ("SOCKS5_PROXY", "ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY"):
        monkeypatch.delenv(name, raising=False)

    class _Ticker:
        def history(self, **kwargs):
            return [1.0, 2.0]

        def get_news(self, count=0):
            return [{"id": "story-1"}]

    monkeypatch.setattr(
        preflight,
        "socket",
        types.SimpleNamespace(
            create_connection=lambda addr, timeout=None: types.SimpleNamespace(close=lambda: None)
        ),
    )
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=_Ticker, config=None))
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: pytest.fail("no provider probe may run"))


def test_r18_health_flags_a_proxy_variable_exported_as_an_empty_string(monkeypatch):
    from yialpha.monitoring.preflight import run_health

    _stub_health_probes(monkeypatch)
    monkeypatch.setenv("HTTP_PROXY", "")
    result = run_health()
    assert [c for c in result["checks"] if c["name"] == _ROW] == [
        {"name": _ROW, "ok": False, "hint": _HINT}
    ]
    assert result["ok"] is False


def test_r18_health_treats_a_blank_proxy_variable_as_empty(monkeypatch):
    from yialpha.monitoring.preflight import run_health

    _stub_health_probes(monkeypatch)
    monkeypatch.setenv("ALL_PROXY", "   ")
    names = [c["name"] for c in run_health()["checks"]]
    assert names.count(_ROW) == 1


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"HTTP_PROXY": "", "HTTPS_PROXY": "http://127.0.0.1:8086"},
        {"ALL_PROXY": "socks5h://127.0.0.1:1080"},
    ],
)
def test_r18_health_adds_no_row_when_a_proxy_variable_is_usable(monkeypatch, env):
    """Variables absent, or at least one usable: the healthy paths keep their
    exact row list."""
    from yialpha.monitoring.preflight import run_health

    _stub_health_probes(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with_blank = [c["name"] for c in run_health()["checks"]]
    # The same environment with the blank variable removed: an identical list.
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    assert with_blank == [c["name"] for c in run_health()["checks"]]
    assert _ROW not in with_blank


def test_r18_health_row_judges_the_variables_proxy_map_reads():
    """The row must judge exactly what the seven ``proxies=proxy_map()`` call
    sites act on: the names preflight lists are the names proxy_map reads."""
    import yialpha.monitoring.preflight as preflight
    from yialpha.dataflows.utils import proxy_map

    read_by_proxy_map = set(re.findall(r'environ\.get\("([A-Z_]+)"\)', inspect.getsource(proxy_map)))
    assert read_by_proxy_map
    assert read_by_proxy_map == set(preflight._PROXY_MAP_VARS)


def test_r18_health_route_serves_the_row_for_an_empty_proxy_variable(client, monkeypatch):
    _stub_health_probes(monkeypatch)
    monkeypatch.setenv("HTTP_PROXY", "")
    response = client.get("/api/health")
    assert response.status_code == 200, response.text
    assert [c for c in response.json()["checks"] if c["name"] == _ROW] == [
        {"name": _ROW, "ok": False, "hint": _HINT}
    ]


# --------------------------------------------------------------------------- #
# F5. .env edits are seen by a long-lived server
# --------------------------------------------------------------------------- #

_PROBE_VAR = "YIALPHA_R18_DOTENV_PROBE"


@pytest.fixture
def tmp_dotenv(monkeypatch, tmp_path):
    """Point the runner at a throw-away .env; the probe variable starts unset."""
    path = tmp_path / ".env"
    monkeypatch.setattr(runner, "_DOTENV_PATH", path)
    monkeypatch.delenv(_PROBE_VAR, raising=False)
    return path


def _spawn_env_printer(monkeypatch):
    """Make runner.spawn start a plain interpreter that prints one variable."""
    code = f"import os; print(os.environ.get({_PROBE_VAR!r}))"
    monkeypatch.setattr(
        runner, "_build_cmd", lambda ticker, date, asset_type: [sys.executable, "-c", code]
    )


def _spawn_and_wait(monkeypatch, ticker: str) -> runner.TaskState:
    """spawn() on a fresh registry, then wait for the watcher to finish."""
    monkeypatch.setattr(runner, "registry", runner.TaskRegistry())

    async def main() -> runner.TaskState:
        task_id = await runner.spawn(ticker, _DAY, "stock")
        pending = [task for task in runner._WATCH_TASKS if not task.done()]
        await asyncio.wait_for(asyncio.gather(*pending), timeout=60)
        state = runner.registry.get(task_id)
        assert state is not None
        return state

    return asyncio.run(main())


def test_r18_a_dotenv_edit_between_two_spawns_reaches_the_next_child(monkeypatch, logs_root, tmp_dotenv):
    """F5 (P2). ``load_dotenv`` runs once, at import: the second child used to
    inherit the value the server had read at start."""
    _spawn_env_printer(monkeypatch)
    tmp_dotenv.write_text(f"{_PROBE_VAR}=first\n", encoding="utf-8")
    # What load_dotenv left in the environment when the server started.
    monkeypatch.setattr(runner, "_START_FILE_VALUES", {_PROBE_VAR: "first"})
    monkeypatch.setenv(_PROBE_VAR, "first")

    first = _spawn_and_wait(monkeypatch, "AAPL")
    assert (first.status, first.log_tail) == ("done", ["first"])

    tmp_dotenv.write_text(f"{_PROBE_VAR}=second\n", encoding="utf-8")  # the operator edits .env
    second = _spawn_and_wait(monkeypatch, "MSFT")
    assert (second.status, second.log_tail) == ("done", ["second"])
    assert os.environ[_PROBE_VAR] == "second"


def test_r18_an_operator_export_survives_the_dotenv_refresh(monkeypatch, tmp_dotenv):
    """Explicit environment beats .env — the rule python-dotenv itself follows:
    a value that differs from the file's start-time value is never touched."""
    monkeypatch.setattr(
        runner,
        "_START_FILE_VALUES",
        {
            "YIALPHA_R18_FOLLOW": "v1",
            "YIALPHA_R18_OVERRIDE": "v1",
            "YIALPHA_R18_REMOVED": "v1",
        },
    )
    monkeypatch.delenv("YIALPHA_R18_LATE_FILE", raising=False)
    for key, value in (
        ("YIALPHA_R18_FOLLOW", "v1"),  # came from .env at start, untouched since
        ("YIALPHA_R18_OVERRIDE", "operator"),  # exported by the operator: wins
        ("YIALPHA_R18_LATE_EXPORT", "operator"),  # not in .env at start, exported since
        ("YIALPHA_R18_REMOVED", "v1"),  # in .env at start, since deleted from the file
    ):
        monkeypatch.setenv(key, value)
    tmp_dotenv.write_text(
        "YIALPHA_R18_FOLLOW=v2\n"
        "YIALPHA_R18_OVERRIDE=v2\n"
        "YIALPHA_R18_LATE_EXPORT=v2\n"
        "YIALPHA_R18_LATE_FILE=v2\n",
        encoding="utf-8",
    )

    assert runner.refresh_env_from_dotenv() == 3

    env = os.environ
    assert env["YIALPHA_R18_FOLLOW"] == "v2"  # follows the file
    assert env["YIALPHA_R18_LATE_FILE"] == "v2"  # unset + new in the file: set
    assert env["YIALPHA_R18_OVERRIDE"] == "operator"  # never touched
    assert env["YIALPHA_R18_LATE_EXPORT"] == "operator"  # never touched
    # In .env at start and deleted from it since: the variable still held the
    # file's value, so it goes with the key (round-18 review — it used to
    # stay, and the web kept spawning with a key a terminal run no longer had).
    assert "YIALPHA_R18_REMOVED" not in env


def test_r18_a_key_without_a_value_never_clears_the_environment(monkeypatch):
    monkeypatch.setattr(runner, "_read_dotenv", lambda path: {"YIALPHA_R18_FOLLOW": None})
    monkeypatch.setattr(runner, "_START_FILE_VALUES", {"YIALPHA_R18_FOLLOW": "v1"})
    monkeypatch.setenv("YIALPHA_R18_FOLLOW", "v1")
    assert runner.refresh_env_from_dotenv() == 0
    assert os.environ["YIALPHA_R18_FOLLOW"] == "v1"


def test_r18_a_missing_dotenv_changes_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "_DOTENV_PATH", tmp_path / "no-such.env")
    assert runner.refresh_env_from_dotenv() == 0


def test_r18_a_dotenv_that_cannot_be_read_is_a_warning_never_an_error(monkeypatch, tmp_path, caplog):
    # The file exists and cannot be read — distinct from a missing one, which
    # is a legitimate state and says nothing. An existing, EMPTY file is {}:
    # every key it defined at start then follows the file off.
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "_DOTENV_PATH", tmp_path / ".env")

    def refused(path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(runner, "dotenv_values", refused)
    with caplog.at_level(logging.WARNING, logger="web.runner"):
        assert runner.refresh_env_from_dotenv() == 0
    assert "cannot be read" in caplog.text


def test_r18_the_health_page_applies_dotenv_edits_before_probing(client, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(runner, "refresh_env_from_dotenv", lambda: calls.append("dotenv"))
    monkeypatch.setattr(
        health, "run_health", lambda: calls.append("health") or {"ok": True, "checks": []}
    )
    assert client.get("/api/health").json() == {"ok": True, "checks": []}
    assert calls == ["dotenv", "health"]


# --------------------------------------------------------------------------- #
# F6. The reason of a crash reaches the task page
# --------------------------------------------------------------------------- #

_CRASH_OUTPUT = [
    "🛡️ robust orchestrator | tickers=['AAPL'] date=2026-06-10 workers=1",
    "[AAPL] ▶️ attempt 3/3 → log robust_AAPL_20260610_120000_a3.log",
    "[AAPL] ⚠️ attempt 3 failed (exit 1, wall 5s) → retry",
    "",
    "=== 健壮编排完成：0/1 成功 ===",
    "ticker     状态       尝试  报告/原因",
    "AAPL       ❌         3  exit 1 "
    "(log=/srv/yialpha/logs/robust/robust_AAPL_20260610_120000_a3.log)",
    "",
]


class _ReplayedProc:
    """A run_robust child whose stdout is replayed line by line, then exits."""

    pid = 4242

    def __init__(self, lines, rc):
        self._pending = [line.encode("utf-8") + b"\n" for line in lines]
        self._rc = rc
        self.stdout = self

    async def readline(self):
        return self._pending.pop(0) if self._pending else b""

    async def wait(self):
        return self._rc


def _replay_child(monkeypatch, lines, rc):
    proc = _ReplayedProc(lines, rc)

    async def fake_exec(*cmd, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)


def test_r18_a_crash_carries_the_last_meaningful_output_line_into_the_task(monkeypatch, logs_root):
    """F6 (P2). The task page used to show the bare exit code; the reason was
    in a log file on the server's disk."""
    _replay_child(monkeypatch, _CRASH_OUTPUT, rc=1)
    state = _spawn_and_wait(monkeypatch, "AAPL")
    assert state.status == "error"
    assert state.error == (
        "run_robust exited 1: AAPL ❌ 3 exit 1 "
        "(log=/srv/yialpha/logs/robust/robust_AAPL_20260610_120000_a3.log)"
    )
    assert runner.registry.is_busy() is False


@pytest.mark.parametrize(
    ("rc", "lines", "expected"),
    [
        (2, ["usage: run_robust.py [-h] ...", "run_robust.py: error: bad --date"], "run_robust exited 2"),
        (1, [], "run_robust exited 1"),
        (1, ["", "=== === ==="], "run_robust exited 1"),
    ],
)
def test_r18_a_usage_error_or_a_silent_crash_keeps_the_bare_exit_code(
    monkeypatch, logs_root, rc, lines, expected
):
    _replay_child(monkeypatch, lines, rc)
    assert _spawn_and_wait(monkeypatch, "AAPL").error == expected


def test_r18_the_crash_line_is_trimmed_to_about_200_characters(monkeypatch, logs_root):
    _replay_child(monkeypatch, ["x" * 500], rc=1)
    assert _spawn_and_wait(monkeypatch, "AAPL").error == "run_robust exited 1: " + "x" * 200 + "…"


# --------------------------------------------------------------------------- #
# F8 / F9. Launch failure and 500 responses
# --------------------------------------------------------------------------- #


def _assert_security_headers(response):
    assert response.headers["content-security-policy"] == _CONTENT_SECURITY_POLICY
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_r18_a_launch_failure_is_a_json_500_and_leaves_the_slot_free(monkeypatch, logs_root):
    """F8 (P3). The browser used to get a text/plain 500 with no reason."""
    async def no_process(*cmd, **kwargs):
        raise OSError("process creation failed")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_process)
    with _server(monkeypatch, raise_server_exceptions=False) as c:
        failed = c.post("/api/analyze", json={"ticker": "AAPL", "date": _DAY})
        assert failed.status_code == 500
        assert failed.json() == {"detail": "process creation failed"}
        _assert_security_headers(failed)
        assert runner.registry.is_busy() is False
        [state] = runner.registry.tasks.values()
        assert state.status == "error"
        assert "failed to start analysis" in state.error
        assert c.get(f"/api/tasks/{state.task_id}").json()["status"] == "error"

        seen = _recording_spawn(monkeypatch)
        again = c.post("/api/analyze", json={"ticker": "MSFT", "date": _DAY})
    assert again.status_code == 200, again.text
    assert seen == [("MSFT", _DAY, "auto", "en")]


def test_r18_an_unhandled_exception_is_a_500_with_the_security_headers(monkeypatch, logs_root):
    """F9 (P3). add_security_headers is a user middleware, so it sits INSIDE
    ServerErrorMiddleware: the 500 that middleware builds never passed
    through it."""
    def boom():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(store, "list_tickers", boom)
    with _server(monkeypatch, raise_server_exceptions=False) as c:
        response = c.get("/api/tickers")
    assert response.status_code == 500
    assert response.json() == {"detail": "internal server error"}
    _assert_security_headers(response)
    assert "disk on fire" not in response.text


# --------------------------------------------------------------------------- #
# F14. latest_date: the run that was written last
# --------------------------------------------------------------------------- #


def _write_state_log(logs_root, ticker, key, decision, mtime):
    path = logs_root / ticker / "YiAlphaStrategy_logs" / f"full_states_log_{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "company_of_interest": ticker,
                "trade_date": "2026-09-19",
                "final_trade_decision": decision,
            }
        ),
        encoding="utf-8",
    )
    os.utime(path, (mtime, mtime))


def test_r18_the_latest_run_is_the_one_written_last_not_the_last_name(monkeypatch, logs_root):
    """F14 (P3). ``sorted(dates)`` orders same-day venues plain < _perp <
    _spot, so the spot run was "latest" whichever ran last."""
    _write_state_log(logs_root, "BTCUSDT", "2026-09-19_spot", "**Rating**: Sell", mtime=1_000)
    _write_state_log(logs_root, "BTCUSDT", "2026-09-19_perp", "**Rating**: Buy", mtime=3_000)
    [card] = store.list_tickers()
    assert (card["latest_date"], card["latest_rating"]) == ("2026-09-19_perp", "Buy")

    # The plain file sorts FIRST but was written last: it is the latest run.
    _write_state_log(logs_root, "BTCUSDT", "2026-09-19", "**Rating**: Hold", mtime=5_000)
    [card] = store.list_tickers()
    assert (card["latest_date"], card["latest_rating"]) == ("2026-09-19", "Hold")
    assert card["run_count"] == 3
    # The timeline itself keeps its (name) order.
    assert store.list_runs("BTCUSDT")["dates"] == [
        "2026-09-19",
        "2026-09-19_perp",
        "2026-09-19_spot",
    ]
    # An OLDER date written later than everything else is not the latest run:
    # re-running Friday on Monday must not put Friday back on the card.
    _write_state_log(logs_root, "BTCUSDT", "2026-09-12", "**Rating**: Sell", mtime=9_000)
    [card] = store.list_tickers()
    assert (card["latest_date"], card["latest_rating"]) == ("2026-09-19", "Hold")
    assert card["run_count"] == 4


def test_r18_equal_write_times_and_unstatable_files_go_to_the_last_name(monkeypatch, logs_root):
    """F14 follow-up. Three log files written back to back share a clock
    tick, so their mtimes are equal; ``max`` on (date, mtime) alone returned
    the FIRST name there (the plain run), and for files that cannot be
    stat'ed. Both go to the last name, which is what ``dates[-1]`` did before
    round 18 and what the home card showed for years."""
    for key in ("2026-09-19", "2026-09-19_perp", "2026-09-19_spot"):
        _write_state_log(logs_root, "BTCUSDT", key, "**Rating**: Buy", mtime=2_000)
    [card] = store.list_tickers()
    assert card["latest_date"] == "2026-09-19_spot"

    real_stat = Path.stat

    def no_stat(self, *args, **kwargs):
        if self.name.startswith("full_states_log_"):
            raise OSError("stat unavailable")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", no_stat)
    _write_state_log(logs_root, "BTCUSDT", "2026-09-12", "**Rating**: Sell", mtime=9_000)
    [card] = store.list_tickers()
    assert card["latest_date"] == "2026-09-19_spot"  # the latest date, its last name


# --------------------------------------------------------------------------- #
# F11 / F12 / F13. Front end (source pins, the style of test_web_security.py)
# --------------------------------------------------------------------------- #


def _read(name: str) -> str:
    return (_STATIC / name).read_text(encoding="utf-8")


def test_r18_the_task_poll_is_guarded_by_a_route_token():
    """F11 (P3). A poll that resolved after navigation used to redraw the task
    card over the next view and to re-arm the interval route() had cleared."""
    source = _read("app.js")
    assert "let routeToken = 0;" in source
    # route() invalidates every poll that is still in flight.
    assert "function route() {\n    routeToken += 1;\n    stopPoll();\n" in source
    # The view keeps the token it started under and re-reads the hash the way
    # route() parses it (the hashchange event may still be queued).
    assert "const token = routeToken;\n    const onThisTask = () => {" in source
    assert 'parts[0] === "task" && tryDecode(parts[1]) === taskId' in source
    # After the await: back out before draw(), before painting an error over
    # the next view, before re-arming.
    assert "if (!onThisTask()) return st.status;" in source
    assert 'if (!onThisTask()) return "error";' in source
    re_arm = "pollHandle = setInterval(poll, 4000);"
    assert f'if (firstStatus === "running" && onThisTask()) {re_arm}' in source
    assert f'if (firstStatus === "running") {re_arm}' not in source


def test_r18_md_tolerates_a_non_string_field():
    """F12 (P3). ``(text || "").trim()`` threw on a number or an object, and
    the view stayed on the loading skeleton."""
    source = _read("app.js")
    assert 'const t = String(text == null ? "" : text).trim();' in source
    assert 'const t = (text || "").trim();' not in source


def test_r18_counts_interpolated_into_html_go_through_esc():
    """F13 (P3). Product-written counts bypassed the escaping helper."""
    source = _read("app.js")
    for needle in (
        '.replace("{n}", () => esc(core))',
        '.replace("{n}", () => esc(stale))',
        '.replace("{n}", () => esc(opt))',
        "<td>${esc(c.n)}</td>",
        "<td>${esc(b.n)}</td>",
        "<td>${esc(b.directional_n)}</td>",
        "<p><strong>${esc(d.hits || 0)}/${esc(d.n || 0)} (${pct(d.hit_rate)})</strong></p>",
    ):
        assert needle in source, needle
    for raw in ("<td>${c.n}</td>", "<td>${b.n}</td>", "<td>${b.directional_n}</td>", "${d.hits || 0}"):
        assert raw not in source, raw


def test_r18_the_compare_tooltip_escapes_the_series_name():
    """F13 (P3). The series name is a directory name under the logs root,
    concatenated into an HTML tooltip."""
    source = _read("charts.js")
    assert '" " + escapeHTML(p.seriesName) + ": "' in source
    assert '" " + p.seriesName + ": "' not in source


def test_r18_the_static_urls_bumped_so_browsers_drop_the_old_scripts():
    """The three files above changed: a browser holding the cached copies
    would keep running the old code until its heuristic freshness expired."""
    html = _read("index.html")
    assert '/static/app.js?v=16' in html
    assert '/static/charts.js?v=9' in html
    assert '/static/i18n.js?v=12' in html


def test_r18_the_accuracy_view_says_when_degraded_runs_are_left_out():
    """The report leaves DEGRADED runs out of every aggregate; the view must
    say how many, or the exclusion is invisible on the page."""
    source = _read("app.js")
    assert "data.excluded_degraded" in source
    assert 't("accuracy_degraded")' in source
    assert 't("accuracy_degraded_scored")' in source
    # The line sits between the scanned counts and the direction card.
    scanned_at = source.index("esc(scanned)")
    line_at = source.index("${degradedLine}")
    card_at = source.index("accuracy_direction")
    assert scanned_at < line_at < card_at


def test_r18_a_key_removed_from_dotenv_follows_the_file_off(monkeypatch):
    """Deleted, or commented out: a variable that still holds the value the
    file gave it goes with it — the web kept spawning with a key a terminal
    run no longer had (round-18 review)."""
    monkeypatch.setattr(runner, "_START_FILE_VALUES", {"YIALPHA_R18_GONE": "v1", "YIALPHA_R18_KEPT": "k"})
    monkeypatch.setenv("YIALPHA_R18_GONE", "v1")
    monkeypatch.setenv("YIALPHA_R18_KEPT", "k")
    # The operator exported their own value for the same name: it stays.
    monkeypatch.setenv("YIALPHA_R18_OURS", "operator")
    monkeypatch.setattr(runner, "_START_FILE_VALUES", {"YIALPHA_R18_GONE": "v1", "YIALPHA_R18_KEPT": "k", "YIALPHA_R18_OURS": "v1"})
    monkeypatch.setattr(runner, "_read_dotenv", lambda path: {"YIALPHA_R18_KEPT": "k2"})

    assert runner.refresh_env_from_dotenv() == 2

    assert "YIALPHA_R18_GONE" not in os.environ
    assert os.environ["YIALPHA_R18_KEPT"] == "k2"
    assert os.environ["YIALPHA_R18_OURS"] == "operator"

    # An existing file that defines no key at all: everything it last gave
    # the environment goes — including the value the refresh itself applied
    # a moment ago (a missing file is "unknown" and changes nothing).
    monkeypatch.setattr(runner, "_read_dotenv", lambda path: {})

    assert runner.refresh_env_from_dotenv() == 1

    assert "YIALPHA_R18_GONE" not in os.environ
    assert "YIALPHA_R18_KEPT" not in os.environ
    assert os.environ["YIALPHA_R18_OURS"] == "operator"


def test_r18_an_unreadable_dotenv_strips_nothing(monkeypatch, caplog):
    """An unreadable file means "unknown", not "defines no keys": treating it
    as empty would strip every key the file defines."""
    monkeypatch.setattr(runner, "_START_FILE_VALUES", {"YIALPHA_R18_STAY": "v1"})
    monkeypatch.setenv("YIALPHA_R18_STAY", "v1")
    monkeypatch.setattr(runner, "_read_dotenv", lambda path: None)

    with caplog.at_level(logging.WARNING, logger="web.runner"):
        assert runner.refresh_env_from_dotenv() == 0
    assert os.environ["YIALPHA_R18_STAY"] == "v1"
