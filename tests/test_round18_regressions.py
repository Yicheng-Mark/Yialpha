"""Round 18 regressions (2026-12-13 audit).

What these pin:

* **A past analysis date is a source limit, not a core miss.** Yahoo's news
  feeds hand out only the most recent stories; for an analysis date further
  back the vendor answers and has nothing. That used to be a core
  ``no_data`` sentinel, so ``run_robust.py`` re-ran a finished analysis three
  times and exited 1 — every Monday-morning run dated Friday. The vendor now
  raises a typed ``SourceWindowUnavailableError`` and the router records a
  ``source_limit`` event that is listed and disclosed but never counted.
* **A malformed date from the model is an instructive answer, not a crash.**
  The news tools normalise the unambiguous date shapes and answer anything
  else with a message the model can act on; the old path let the vendor's
  ``ValueError`` abort the whole run, and every retry replayed the same call.
* **The orchestrator's own failure modes** (``scripts/run_robust.py``):
  surrounding whitespace on a ticker made every attempt "fail"; ``--reports-root``
  moved only the lookup, never the child's write root; a state log left by an
  earlier run judged the attempt; a perpetual that ``auto`` ran as legacy
  ``crypto`` was retried three times for a verdict that cannot change; the
  summary row of a degraded run accepted by ``--allow-degraded`` looked clean.
* **The batch runner files a ticker under its cleaned spelling** (``aapl``
  and ``AAPL`` used to be two identities).

Hermetic: yfinance is replaced by fakes, children are fakes, no network, no LLM.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import yialpha.agents.utils.news_data_tools as news_tools
import yialpha.dataflows.yfinance_news as yfn
from yialpha.agents.utils.news_data_tools import get_news
from yialpha.dataflows import interface, quality
from yialpha.dataflows.config import reset_config, set_config
from yialpha.dataflows.errors import (
    NoMarketDataError,
    SourceWindowUnavailableError,
    VendorNotConfiguredError,
)
from yialpha.reporting import _render_data_quality


@pytest.fixture(autouse=True)
def _clean_run_context():
    quality.reset_quality()
    reset_config()
    yield
    quality.reset_quality()
    reset_config()


def _story(published: str | None, title: str = "Title") -> dict:
    content = {
        "title": title,
        "summary": "summary",
        "provider": {"displayName": "Source"},
        "canonicalUrl": {"url": f"https://example.invalid/{title}"},
    }
    if published is not None:
        content["pubDate"] = published
    return {"content": content}


class _FakeTicker:
    stories: list[dict] = []

    def __init__(self, _symbol):
        pass

    def get_news(self, count=10, tab="news"):
        return list(self.stories)


@pytest.fixture()
def fake_yahoo(monkeypatch):
    def _install(stories):
        _FakeTicker.stories = stories
        monkeypatch.setattr(yfn.yf, "Ticker", _FakeTicker)
    return _install


# --------------------------------------------------------------------------- #
# the vendor: which miss is which
# --------------------------------------------------------------------------- #

# The feeds on 2026-12-13: the oldest story is from the 12th.
_OLD = "2026-12-12T10:00:00Z"
_NEW = "2026-12-13T01:00:00Z"
# The Monday-morning run: Friday the 9th as the analysis date.
_START, _END = "2026-12-03", "2026-12-09"


@pytest.mark.unit
def test_window_older_than_the_feed_is_a_source_limit(fake_yahoo):
    fake_yahoo([_story(_NEW), _story(_OLD)])

    with pytest.raises(SourceWindowUnavailableError) as caught:
        yfn.get_news_yfinance("NVDA", _START, _END)

    # Still a NoMarketDataError: the vendor chain moves on exactly as before.
    assert isinstance(caught.value, NoMarketDataError)
    assert caught.value.detail == (
        f"no yfinance news within {_START}..{_END} — the source only carries the most "
        "recent stories (2 returned, the oldest published 2026-12-12 10:00 UTC)"
    )
    assert caught.value.symbol == "NVDA"


@pytest.mark.unit
def test_a_story_at_the_window_edge_is_served(fake_yahoo):
    # 2026-12-10T00:00Z is the last instant of the 12-09 window
    # (``[start, end + 1 day]`` in the filter): in the window, not beyond it.
    fake_yahoo([_story("2026-12-10T00:00:00Z")])

    out = yfn.get_news_yfinance("NVDA", _START, _END)

    assert out.count("### ") == 1
    assert f"## NVDA News, from {_START} to {_END}:" in out


@pytest.mark.unit
def test_feed_older_than_the_window_stays_a_plain_miss(fake_yahoo):
    # Stories BEFORE the window's start say nothing about the feed's health
    # for this window; that is the ordinary "nothing here" answer.
    fake_yahoo([_story("2026-12-01T10:00:00Z")])

    with pytest.raises(NoMarketDataError) as caught:
        yfn.get_news_yfinance("NVDA", _START, _END)

    assert not isinstance(caught.value, SourceWindowUnavailableError)
    assert caught.value.detail == f"no yfinance news within {_START}..{_END}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "stories",
    [
        pytest.param([], id="empty-feed"),
        pytest.param([_story(None)], id="undated-only"),
        pytest.param([_story(_NEW), _story(None)], id="newer-plus-undated"),
    ],
)
def test_empty_or_undated_feed_is_never_declared_healthy(fake_yahoo, stories):
    # A feed that answers nothing, or whose stories carry no date, has not
    # shown that it is up: that stays a core miss (fail-closed).
    fake_yahoo(stories)

    with pytest.raises(NoMarketDataError) as caught:
        yfn.get_news_yfinance("NVDA", _START, _END)

    assert not isinstance(caught.value, SourceWindowUnavailableError)


@pytest.mark.unit
def test_global_news_past_date_is_a_source_limit(monkeypatch):
    monkeypatch.setattr(
        yfn, "_cached_search_news",
        lambda query, count: [_story(_NEW), _story(_OLD)],
    )
    set_config({"global_news_queries": ["markets"], "global_news_lookback_days": 7,
                "global_news_article_limit": 10})

    with pytest.raises(SourceWindowUnavailableError) as caught:
        yfn.get_global_news_yfinance(_END)

    assert caught.value.detail.startswith(f"no yfinance global news within 2026-12-02..{_END} —")

    # Dated stories inside the window: served as before.
    monkeypatch.setattr(
        yfn, "_cached_search_news",
        lambda query, count: [_story("2026-12-05T12:00:00Z", "In window")],
    )
    out = yfn.get_global_news_yfinance(_END)
    assert "### In window" in out


# --------------------------------------------------------------------------- #
# the router and the ledger
# --------------------------------------------------------------------------- #

def _news_chain(monkeypatch, miss):
    def yf(ticker, start_date, end_date):
        raise miss

    def av(ticker, start_date, end_date):
        raise VendorNotConfiguredError("ALPHA_VANTAGE_API_KEY environment variable is not set.")

    monkeypatch.setitem(interface.VENDOR_METHODS, "get_news", {"yfinance": yf, "alpha_vantage": av})
    set_config({"data_vendors": {"news_data": "yfinance,alpha_vantage"}})


@pytest.mark.unit
def test_router_records_a_source_limit_and_answers_the_model(fake_yahoo, monkeypatch):
    # The real vendor raises the typed miss; the chain tail (a free Alpha
    # Vantage key) cannot serve either.
    fake_yahoo([_story(_NEW), _story(_OLD)])

    def av(ticker, start_date, end_date):
        raise VendorNotConfiguredError("plan does not include this endpoint")

    monkeypatch.setitem(interface.VENDOR_METHODS["get_news"], "alpha_vantage", av)
    set_config({"data_vendors": {"news_data": "yfinance,alpha_vantage"}})

    out = interface.route_to_vendor("get_news", "NVDA", _START, _END)

    # The grounding prefix the prompts know is kept…
    assert out.startswith("NO_DATA_AVAILABLE:")
    # …and the model is told why, so it does not read a delisting into it.
    assert "does not look back that far" in out
    assert "do not estimate or fabricate values" in out
    assert "may be invalid, delisted" not in out

    events = quality.snapshot_quality()
    assert [(e["method"], e["kind"]) for e in events] == [("get_news", quality.KIND_SOURCE_LIMIT)]
    summary = quality.summarize_quality(events)
    assert summary["core_sentinel_count"] == 0  # run_robust reads this
    assert summary["source_limit_count"] == 1
    assert summary["data_vacuum"] is False


@pytest.mark.unit
def test_plain_no_data_sentinel_is_unchanged(monkeypatch):
    # The ordinary miss keeps its kind, its count and its text.
    _news_chain(monkeypatch, NoMarketDataError("NVDA", "NVDA", "no yfinance news within 2026-12-03..2026-12-09"))

    out = interface.route_to_vendor("get_news", "NVDA", _START, _END)

    assert "The symbol may be invalid, delisted, not covered" in out
    events = quality.snapshot_quality()
    assert [(e["method"], e["kind"]) for e in events] == [("get_news", quality.KIND_NO_DATA)]
    assert quality.summarize_quality(events)["core_sentinel_count"] == 1


@pytest.mark.unit
def test_report_discloses_the_source_limit_without_the_degraded_banner():
    quality.record_sentinel(
        "get_news", quality.KIND_SOURCE_LIMIT,
        f"no yfinance news within {_START}..{_END} — the source only carries the most recent "
        "stories (2 returned, the oldest published 2026-12-12 10:00 UTC)",
    )
    quality.record_sentinel(
        "get_global_news", quality.KIND_SOURCE_LIMIT, "…nothing within 2026-12-02..2026-12-09",
    )
    summary = quality.summarize_quality(quality.snapshot_quality())

    text = _render_data_quality(summary)

    assert "DEGRADED RUN" not in text
    assert "Note: 2 data requests asked for a window the source cannot look back into" in text
    assert f"- `get_news` (source_limit): no yfinance news within {_START}..{_END} —" in text
    assert "- `get_global_news` (source_limit)" in text
    # The singular form reads as one request.
    only_one = dict(summary, sentinels=summary["sentinels"][:1])
    assert "Note: 1 data request asked for a window" in _render_data_quality(only_one)
    # Old state logs have no source_limit_count field; the events still render.
    without_field = {k: v for k, v in summary.items() if k != "source_limit_count"}
    assert "source_limit" in _render_data_quality(without_field)


@pytest.mark.unit
def test_tradeability_treats_a_source_limit_as_auxiliary():
    quality.record_sentinel("get_news", quality.KIND_SOURCE_LIMIT, "feed too recent")
    out = quality.classify_quality(quality.snapshot_quality())
    assert out["tier"] == quality.TIER_DEGRADED_AUXILIARY
    assert out["critical_data_available"] is True
    assert out["critical_missing"] == []


# --------------------------------------------------------------------------- #
# the news tools: a malformed date from the model
# --------------------------------------------------------------------------- #

@pytest.mark.unit
@pytest.mark.parametrize(
    ("given", "routed"),
    [
        ("2026-11-13", "2026-11-13"),
        ("2026-11-13 16:00:00", "2026-11-13"),
        ("2026-11-13T16:00:00", "2026-11-13"),
        ("2026/11/13", "2026-11-13"),
        ("2026.11.13", "2026-11-13"),
        ("2026-1-3", "2026-01-03"),
        (" 2026-11-13 ", "2026-11-13"),
        # The date head of a timestamp is taken whatever the time part says.
        ("2026-11-13T16:00:00+08:00Z", "2026-11-13"),
    ],
)
def test_news_tool_normalises_unambiguous_date_shapes(monkeypatch, given, routed):
    seen = {}

    def fake_router(method, *args):
        seen["args"] = (method, args)
        return "NEWS"

    monkeypatch.setattr(news_tools, "route_to_vendor", fake_router)

    out = get_news.invoke({"ticker": "NVDA", "start_date": given, "end_date": given})

    assert out == "NEWS"
    assert seen["args"] == ("get_news", ("NVDA", routed, routed))


@pytest.mark.unit
@pytest.mark.parametrize(
    "given",
    [
        "13/11/2026",   # day-first or month-first? not guessable
        "11/13/2026",
        "2026-13-01",   # not a date
        "2026113",      # not a date
        "last week",
        "",
    ],
)
def test_news_tool_answers_a_bad_date_instead_of_crashing(monkeypatch, given):
    routed = []
    monkeypatch.setattr(
        news_tools, "route_to_vendor",
        lambda method, *a: routed.append((method, a)) or "NEWS",
    )
    # The graph binds the run's event list before the tool loop starts; the
    # tool runs in a copy of that context and appends to the same list.
    quality.ensure_run_context()

    out = get_news.invoke({"ticker": "NVDA", "start_date": "2026-11-01", "end_date": given})

    assert routed == []  # the vendor never sees the malformed value
    assert out.startswith("INVALID_ARGUMENT:")
    assert "end_date" in out
    assert "YYYY-MM-DD" in out
    assert repr(given) in out
    # The miss is on the ledger: a model that never corrects the call leaves a
    # core miss, so the run is judged on what really happened.
    events = quality.snapshot_quality()
    assert [(e["method"], e["kind"]) for e in events] == [("get_news", quality.KIND_CORE_ERROR)]
    assert f"end_date={given!r}" in events[0]["detail"]


@pytest.mark.unit
def test_global_news_tool_answers_a_bad_date(monkeypatch):
    monkeypatch.setattr(news_tools, "route_to_vendor", lambda *a: pytest.fail("vendor reached"))
    out = news_tools.get_global_news.invoke({"curr_date": "2026/13/01"})
    assert out.startswith("INVALID_ARGUMENT:")
    assert "curr_date" in out


@pytest.mark.unit
def test_a_bad_date_that_the_model_corrects_is_recovered(monkeypatch):
    # First call carries a bad bound, the corrected call reaches the vendor:
    # the ledger shows the miss as recovered, the run is not degraded.
    calls = []

    def router(method, ticker, start_date, end_date):
        calls.append((start_date, end_date))
        return "NEWS"

    monkeypatch.setattr(news_tools, "route_to_vendor", router)
    quality.ensure_run_context()
    news_tools._invalid_bound("get_news", "end_date", "x")
    router("get_news", "NVDA", "2026-11-01", "2026-11-13")
    quality.record_success("get_news")

    summary = quality.summarize_quality(quality.snapshot_quality(), quality.snapshot_core_successes())
    assert summary["core_sentinel_count"] == 0
    assert summary["core_error_count"] == 0


# --------------------------------------------------------------------------- #
# scripts/run_robust.py: the orchestrator's own failure modes
# --------------------------------------------------------------------------- #

_RR_SPEC = importlib.util.spec_from_file_location(
    "run_robust_round18", Path(__file__).resolve().parents[1] / "scripts" / "run_robust.py",
)
rr = importlib.util.module_from_spec(_RR_SPEC)
_RR_SPEC.loader.exec_module(rr)

_DAY = "2026-12-09"


class _Exit0Proc:
    pid = 4242
    returncode = 0

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0


def _write_states_log(root: Path, ticker: str, count: int, *, asset_type: str = "stock",
                      methods=(), mtime: float | None = None) -> Path:
    log_dir = root / ticker / "YiAlphaStrategy_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "asset_type": asset_type,
        "data_quality": {
            "core_sentinel_count": count,
            "sentinels": [
                {"method": m, "kind": "no_data", "detail": "x", "qualifier": ""}
                for m in methods
            ],
        },
    }
    log = log_dir / f"full_states_log_{_DAY}.json"
    log.write_text(json.dumps(payload), encoding="utf-8")
    if mtime is not None:
        os.utime(log, (mtime, mtime))
    return log


def _write_report(reports: Path, ticker: str, mtime: float) -> Path:
    d = reports / f"{ticker}_20261213_120000"
    d.mkdir(parents=True, exist_ok=True)
    cr = d / "complete_report.md"
    cr.write_text("done\n", encoding="utf-8")
    os.utime(cr, (mtime, mtime))
    return cr


@pytest.fixture()
def robust(tmp_path, monkeypatch):
    """Drive ``_run_one_ticker`` with a child that exits 0 at once; nothing is spawned."""
    home = tmp_path / "home" / "logs"
    reports = home / "reports"
    home.mkdir(parents=True)
    monkeypatch.setattr(rr, "_states_root", lambda: home)
    monkeypatch.setattr(rr.time, "sleep", lambda _s: None)
    stage = SimpleNamespace(home=home, reports=reports, spawns=[], on_spawn=None)

    def popen(cmd, **kwargs):
        # Installed for every test that uses this fixture. A test that forgot
        # to stub the child once started a real analysis, which wrote into the
        # developer's real data home for two minutes (2026-12-13).
        stage.spawns.append({"cmd": list(cmd), "kwargs": kwargs})
        if stage.on_spawn is not None:
            stage.on_spawn(len(stage.spawns))
        return _Exit0Proc()

    monkeypatch.setattr(rr.subprocess, "Popen", popen)

    def opts(*extra, tickers=("NVDAUSDT",), reports_root=None):
        argv = [
            "run_robust.py", "--tickers", *tickers, "--date", _DAY,
            "--max-attempts", "3", "--backoff", "0",
            "--reports-root", str(reports_root or reports), *extra,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        return rr._parse_args()

    stage.opts = opts
    return stage


@pytest.mark.unit
def test_robust_parse_strips_ticker_whitespace(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["run_robust.py", "--tickers", " NVDAUSDT ", "AAPL", "--date", _DAY],
    )
    assert rr._parse_args().tickers == ["NVDAUSDT", "AAPL"]


@pytest.mark.unit
def test_lookup_ticker_follows_the_child_cleaning():
    assert rr._lookup_ticker(" aapl+ ") == "AAPL"
    assert rr._lookup_ticker("brk.b") == "BRK.B"
    assert rr._lookup_ticker("NVDAUSDT") == "NVDAUSDT"


@pytest.mark.unit
def test_reports_root_override_moves_the_child_write_root(robust, monkeypatch):
    seen = {}

    def find(root, ticker, pre):
        seen.setdefault("lookup", ticker)
        return Path("new.md")

    def count(root, ticker, date):
        seen["root"] = root
        return 0

    monkeypatch.setattr(rr, "_find_new_report", find)
    monkeypatch.setattr(rr, "_core_sentinel_count", count)

    result = rr._run_one_ticker("NVDAUSDT", _DAY, robust.opts())

    assert result["ok"] is True
    assert "--out" not in robust.spawns[0]["cmd"]  # default: the child argv is unchanged
    assert seen == {"lookup": "NVDAUSDT", "root": robust.home}

    elsewhere = robust.home.parent / "elsewhere" / "reports"
    result = rr._run_one_ticker("nvdAusdt", _DAY, robust.opts(reports_root=elsewhere))

    assert result["ok"] is True
    assert robust.spawns[1]["cmd"][-2:] == ["--out", str(elsewhere.parent)]
    assert robust.spawns[1]["cmd"][3] == "nvdAusdt"  # the child still gets what was typed
    assert seen["root"] == elsewhere.parent
    assert seen["lookup"] == "NVDAUSDT"


@pytest.mark.unit
def test_a_state_log_older_than_the_attempt_is_not_its_evidence(robust):
    # An earlier run of the same date left a CLEAN log. This attempt writes a
    # report but no new log (its log write failed): the old log must not
    # vouch for it.
    _write_states_log(robust.home, "NVDAUSDT", 0, mtime=1000.0)
    later = time.time() + 60
    robust.on_spawn = lambda n: _write_report(robust.reports, "NVDAUSDT", later + n)

    result = rr._run_one_ticker("NVDAUSDT", _DAY, robust.opts())

    assert len(robust.spawns) == 3
    assert result["ok"] is False
    assert "evidence unavailable (the state log on disk predates this attempt)" in result["reason"]

    # A log the attempt itself wrote is its own evidence.
    robust.spawns.clear()
    robust.on_spawn = lambda n: (
        _write_report(robust.reports, "NVDAUSDT", later + 10 * n),
        _write_states_log(robust.home, "NVDAUSDT", 0, mtime=1000.0 + n),
    )
    result = rr._run_one_ticker("NVDAUSDT", _DAY, robust.opts())
    assert result["ok"] is True
    assert len(robust.spawns) == 1


@pytest.mark.unit
def test_a_perp_run_under_auto_is_not_retried(robust):
    # No --asset-type: auto runs NVDAUSDT as legacy crypto (Yahoo tools), Yahoo
    # has no quote for it, every price call is a core miss. Three attempts used
    # to be spent on a verdict that cannot change.
    def child(n):
        _write_report(robust.reports, "NVDAUSDT", time.time() + 60 + n)
        _write_states_log(
            robust.home, "NVDAUSDT", 4, asset_type="crypto",
            methods=["get_stock_data", "get_indicators"], mtime=1000.0 + n,
        )

    robust.on_spawn = child
    result = rr._run_one_ticker("NVDAUSDT", _DAY, robust.opts())

    assert len(robust.spawns) == 1
    assert result["attempts"] == 1
    assert result["ok"] is False and result["degraded"] is True
    assert "DEGRADED: 4 core data sentinel(s)" in result["reason"]
    assert "按资产类别 crypto（Yahoo 工具）运行" in result["reason"]
    assert "--asset-type crypto_perp" in result["reason"]
    assert "不重试（确定性失败）" in result["reason"]


@pytest.mark.unit
def test_other_degraded_runs_say_what_was_missing_and_are_retried(robust):
    def child(n):
        _write_report(robust.reports, "NVDAUSDT", time.time() + 60 + n)
        _write_states_log(
            robust.home, "NVDAUSDT", 1, asset_type="crypto_perp",
            methods=["get_news"], mtime=1000.0 + n,
        )

    robust.on_spawn = child
    result = rr._run_one_ticker(
        "NVDAUSDT", _DAY, robust.opts("--asset-type", "crypto_perp"),
    )

    assert len(robust.spawns) == 3
    assert "资产类别 crypto_perp" in result["reason"]
    assert "没拿到数据的类目: get_news" in result["reason"]
    assert "不重试" not in result["reason"]


@pytest.mark.unit
@pytest.mark.parametrize("ticker", ["BTCUSDT", "BTC-USD", "BTCUSD", "ETH-USD"])
def test_a_whitelisted_coin_under_auto_is_still_retried(robust, ticker):
    # A whitelisted coin reaches Yahoo under legacy crypto whatever its
    # spelling (BTCUSDT resolves to BTC-USD), so its verdict is not called
    # deterministic. The first version of the predicate compared
    # ``normalize_symbol(ticker) != ticker`` and knew only the spellings that
    # get rewritten: Yahoo's own ``BTC-USD`` was called unknown to Yahoo, one
    # transient failure ended the run, and the reason told the operator to
    # pass --asset-type crypto_perp.
    def child(n):
        _write_report(robust.reports, ticker, time.time() + 60 + n)
        _write_states_log(
            robust.home, ticker, 2, asset_type="crypto",
            methods=["get_stock_data"], mtime=1000.0 + n,
        )

    robust.on_spawn = child
    result = rr._run_one_ticker(ticker, _DAY, robust.opts(tickers=(ticker,)))

    assert len(robust.spawns) == 3
    assert result["ok"] is False
    assert "不重试" not in result["reason"]
    assert "--asset-type crypto_perp" not in result["reason"]


@pytest.mark.unit
def test_a_reports_root_with_another_name_is_refused_before_any_child(monkeypatch):
    # The child is handed the PARENT of the reports directory and always
    # writes ``<parent>/reports``; a directory with another name can never be
    # honoured, so every attempt used to be billed and then reported as
    # "exit 0 but no new complete_report.md".
    monkeypatch.setattr(
        sys, "argv",
        ["run_robust.py", "--tickers", "AAPL", "--date", _DAY,
         "--reports-root", str(rr._states_root().parent / "elsewhere" / "myreports")],
    )
    with pytest.raises(SystemExit) as caught:
        rr._parse_args()
    assert caught.value.code == 2
    # The default and any other directory named "reports" still parse.
    monkeypatch.setattr(
        sys, "argv",
        ["run_robust.py", "--tickers", "AAPL", "--date", _DAY,
         "--reports-root", str(rr._states_root().parent / "elsewhere" / "reports")],
    )
    assert rr._parse_args().reports_root.endswith("reports")


@pytest.mark.unit
def test_an_accepted_degraded_run_is_marked_in_the_summary(robust, monkeypatch, capsys):
    monkeypatch.setenv("YIALPHA_DATA_VACUUM_POLICY", "reject")
    monkeypatch.setattr(rr, "_find_new_report", lambda root, ticker, pre: Path("r.md"))
    monkeypatch.setattr(rr, "_core_sentinel_count", lambda root, ticker, date: 7)

    result = rr._run_one_ticker("NVDAUSDT", _DAY, robust.opts("--allow-degraded"))

    assert result["ok"] is True and result["degraded"] is True
    # The exported policy wins over the flag, and that is said out loud.
    assert "--allow-degraded：环境里已有 YIALPHA_DATA_VACUUM_POLICY='reject'" in capsys.readouterr().err
    assert robust.spawns[0]["kwargs"]["env"]["YIALPHA_DATA_VACUUM_POLICY"] == "reject"

    monkeypatch.setattr(rr, "_run_one_ticker", lambda ticker, date, opts: result)
    assert rr.main() == 0
    row = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NVDAUSDT"))
    assert "✅" in row
    assert "⚠️ DEGRADED: 7 core data sentinel(s)" in row


# --------------------------------------------------------------------------- #
# yialpha/batch/runner.py: one identity per ticker
# --------------------------------------------------------------------------- #

@pytest.mark.unit
def test_batch_runner_files_a_ticker_under_its_cleaned_spelling():
    from yialpha.batch.runner import BatchRunner, _clean_ticker

    assert _clean_ticker(" aapl ") == "AAPL"
    assert _clean_ticker("brk.b") == "BRK.B"
    assert _clean_ticker("AAPL+") == "AAPL"
    assert _clean_ticker("0700.HK") == "0700.HK"  # refused by the gate: stripped only

    runner = BatchRunner.__new__(BatchRunner)
    runner.workers = 1
    runner.config = {"batch_dedup_tickers": True}
    runner._run_serial = lambda tickers, date, asset_type: tickers
    assert runner.run(["aapl", " AAPL ", "brk.b"], _DAY) == ["AAPL", "BRK.B"]


# --------------------------------------------------------------------------- #
# tests/conftest.py: ChildLaunchGuard — a real analysis child needs a redirected home
# --------------------------------------------------------------------------- #

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.unit
def test_child_launch_guard_refuses_an_analysis_child_on_the_real_home(_hermetic_children, tmp_path):
    guard = _hermetic_children
    cmd = [sys.executable, str(_SCRIPTS / "run_robust.py"), "--tickers", "NVDAUSDT", "--date", _DAY]

    # Inheriting this process's environment, or a copy of it: refused.
    assert "stub the child launch" in guard.reason(cmd, None)
    assert guard.reason(cmd, dict(os.environ)) != ""
    # The documented way to run a real entry point from a test: allowed.
    home = str(tmp_path / "home")
    assert guard.reason(cmd, dict(os.environ, USERPROFILE=home, HOME=home)) == ""
    # One shell string with quoted, back-slashed paths is read the same way.
    assert guard.reason(f'"{sys.executable}" "{_SCRIPTS / "run_batch.py"}" --tickers X', None) != ""
    # Commands that do not run an analysis are not this guard's business.
    assert guard.reason([sys.executable, "-c", "pass"], None) == ""
    assert guard.reason([sys.executable, str(_SCRIPTS / "trade_ticket.py"), "--ticker", "AAPL"], None) == ""
    assert guard.reason(None, None) == ""


@pytest.mark.unit
def test_child_launch_guard_raises_instead_of_starting_the_child(_hermetic_children):
    # 2026-12-13: a test drove run_robust.py without stubbing the child launch
    # and a real run_batch.py ran against the developer's data home.
    cmd = [sys.executable, str(_SCRIPTS / "run_batch.py"), "--tickers", "X", "--date", _DAY]
    with pytest.raises(RuntimeError, match="stub the child launch"):
        subprocess.Popen(cmd, env=dict(os.environ))
    # The refusal is recorded too, so a test that swallows it still fails.
    assert len(_hermetic_children.attempts) == 1
    assert "run_batch.py" in _hermetic_children.attempts[0]
    _hermetic_children.attempts.clear()


@pytest.mark.unit
def test_a_real_analysis_child_is_never_started_by_the_orchestrator_fixture(robust):
    # The fixture's replacement is in place before any test code runs.
    result = rr._run_one_ticker("NVDAUSDT", _DAY, robust.opts())
    assert [s["cmd"][1] for s in robust.spawns] == [str(rr._PROJECT_ROOT / "scripts" / "run_batch.py")] * 3
    assert result["ok"] is False  # no report appeared; no real child ever ran


# --------------------------------------------------------------------------- #
# yialpha/monitoring/preflight.py: the news probe through the real yfinance
# --------------------------------------------------------------------------- #

_HTML_404 = "<html><head><title>404 Not Found</title></head><body>404 Not Found</body></html>"


_REAL_YF_TICKER = None  # the real class, taken once before any test replaces it


def _drive_real_yfinance(monkeypatch, reply):
    """Run the health check with yfinance's own ``get_news`` deciding what the
    reply means; only the network surfaces are replaced."""
    global _REAL_YF_TICKER
    import pandas as pd
    import yfinance as yf

    import yialpha.monitoring.preflight as preflight

    if _REAL_YF_TICKER is None:
        _REAL_YF_TICKER = yf.Ticker
    real_ticker = _REAL_YF_TICKER
    monkeypatch.setenv("YIALPHA_LLM_PROVIDER", "anthropic")  # native provider: no HTTP probe
    monkeypatch.setattr(
        preflight, "socket",
        SimpleNamespace(
            create_connection=lambda addr, timeout=None: SimpleNamespace(close=lambda: None),
        ),
    )
    monkeypatch.setattr(
        real_ticker, "history", lambda self, **kw: pd.DataFrame({"Close": [1.0, 2.0]}),
    )
    monkeypatch.setattr(yf, "Ticker", lambda name: _TickerWithReply(real_ticker, name, reply, monkeypatch))
    return yf, {c["name"]: c for c in preflight.run_health("SPY")["checks"]}


class _Reply:
    """What yfinance's data layer hands to ``get_news``: a status and a body."""

    def __init__(self, status_code, text="", json_body=None, with_json=True):
        self.status_code = status_code
        self.text = text
        self._json_body = json_body
        self._with_json = with_json

    def json(self):
        if not self._with_json:
            raise json.JSONDecodeError("Expecting value", self.text, 0)
        return self._json_body


def _empty_story_list():
    return _Reply(200, json_body={"data": {"lightyearList": {"main": {"edges": []}}}})


class _TickerWithReply:
    def __init__(self, real_ticker, name, reply, monkeypatch):
        self._stock = real_ticker(name)
        monkeypatch.setattr(self._stock._data, "post", lambda url, body=None, **kw: reply)

    def get_news(self, count=10, tab="news"):
        return self._stock.get_news(count=count, tab=tab)


def _import_yfinance():
    import yfinance as yf

    return yf


def _exception_hiding(yf) -> object:
    """yfinance's ``hide_exceptions`` setting, or ``"<absent>"`` on a release
    that has no such setting (newer releases dropped it)."""
    return getattr(
        getattr(getattr(yf, "config", None), "debug", None), "hide_exceptions", "<absent>"
    )


@pytest.mark.unit
def test_news_probe_is_red_when_yahoo_answers_an_error_page(monkeypatch):
    # yfinance hides a JSON decode error by default and returns []. The probe
    # was added for a retired endpoint that answers HTTP 404 with HTML — and
    # read exactly that shape as green.
    before = _exception_hiding(_import_yfinance())
    yf, checks = _drive_real_yfinance(monkeypatch, _Reply(404, _HTML_404, with_json=False))

    news = checks["yfinance news for SPY"]
    assert news["ok"] is False
    assert "news is a core category" in news["hint"]
    # The library setting is put back exactly as it was (a release without
    # the setting is left without it).
    assert _exception_hiding(yf) == before


@pytest.mark.unit
def test_news_probe_is_green_for_a_real_story_list_and_restores_the_setting(monkeypatch):
    yf, checks = _drive_real_yfinance(monkeypatch, _empty_story_list())

    assert checks["yfinance news for SPY"] == {"name": "yfinance news for SPY", "ok": True, "hint": ""}
    # After the call the setting is yfinance's default, or — on a release
    # that has no such setting — still absent. Never left switched off.
    after_green = _exception_hiding(yf)
    assert after_green in (True, "<absent>")
    # A setting the operator exported as "off" is left off; a release without
    # the setting does not get one invented for it. Set and restored by hand:
    # ``yf.config.debug`` is a fresh proxy on every access whose attributes
    # live in a shared dict, and pytest 9.2's monkeypatch reads the old value
    # from the instance ``__dict__`` — it records "absent", its undo then
    # fails on ``delattr`` and leaves the REST of the shared monkeypatch
    # un-undone (which took 28 later tests down on 2026-12-13).
    debug = yf.config.debug
    if after_green == "<absent>":
        assert "hide_exceptions" not in debug.data
    else:
        debug.hide_exceptions = False
        try:
            _, checks = _drive_real_yfinance(monkeypatch, _empty_story_list())
            assert checks["yfinance news for SPY"]["ok"] is True
            assert debug.hide_exceptions is False
        finally:
            debug.hide_exceptions = after_green


@pytest.mark.unit
def test_news_probe_reports_a_missing_ticker_instead_of_skipping(monkeypatch):
    # With no ticker the price check is red; the news check used to vanish
    # from the list (10 rows instead of 11).
    import yfinance as yf

    import yialpha.monitoring.preflight as preflight

    def no_ticker(_name):
        raise RuntimeError("no ticker")

    monkeypatch.setenv("YIALPHA_LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(yf, "Ticker", no_ticker)
    monkeypatch.setattr(
        preflight, "socket",
        SimpleNamespace(
            create_connection=lambda addr, timeout=None: SimpleNamespace(close=lambda: None),
        ),
    )
    checks = preflight.run_health("SPY")["checks"]

    names = [c["name"] for c in checks]
    assert names.count("yfinance news for SPY") == 1
    news = next(c for c in checks if c["name"] == "yfinance news for SPY")
    assert news["ok"] is False
    assert news["hint"] == (
        "not probed: the yfinance ticker could not be created (see the price check)"
    )


# --------------------------------------------------------------------------- #
# yialpha/dataflows/binance.py: the transport under retries
# --------------------------------------------------------------------------- #

import yialpha.dataflows.binance as bn  # noqa: E402
from yialpha.dataflows.errors import VendorTransportError  # noqa: E402


class _Resp:
    def __init__(self, status_code=200, text="[]", json_data=None, headers=None):
        self.status_code = status_code
        self.text = text
        self.content = text.encode("utf-8")
        self._json = json_data
        self.headers = headers or {}

    def json(self):
        if self._json is None:
            raise ValueError("no json configured")
        return self._json


class _CutBody:
    """A response whose body dies mid-transfer the moment it is read."""

    status_code = 200

    @property
    def content(self):
        raise requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead")


class _Scripted:
    """Fake ``requests.get`` playing back a sequence; the last entry repeats."""

    def __init__(self, results):
        self._results = list(results)
        self.calls = 0

    def __call__(self, url, params=None, **kwargs):
        self.calls += 1
        result = self._results[min(self.calls - 1, len(self._results) - 1)]
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture()
def _binance_transport(monkeypatch):
    set_config({"binance_http_retries": 2, "binance_http_keepalive": False})
    monkeypatch.setattr(bn.time, "sleep", lambda _s: None)
    yield monkeypatch
    reset_config()


def _klines():
    return bn._http_get("/fapi/v1/klines", {"symbol": "BTCUSDT"}, "BTCUSDT", "BTCUSDT")


@pytest.mark.unit
def test_connect_timeout_is_ten_seconds():
    # 5 s was inside the measured tail of a proxied handshake (3.4–4.6 s, at
    # times over 5 s); the read bound is unchanged.
    assert bn._TIMEOUT == (10, 30)


@pytest.mark.unit
def test_a_body_cut_mid_transfer_is_retried(_binance_transport):
    # ``requests`` streams lazily: the body used to be read after the retry
    # loop, so a cut klines page failed on its first occurrence with every
    # retry still unspent.
    scripted = _Scripted([_CutBody(), _Resp(text="[[1]]", json_data=[[1]])])
    _binance_transport.setattr(bn.requests, "get", scripted)

    assert _klines() == [[1]]
    assert scripted.calls == 2


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.InvalidURL("bad url"),
        requests.exceptions.MissingSchema("no scheme"),
        requests.exceptions.InvalidProxyURL("bad proxy"),
        requests.exceptions.TooManyRedirects("loop"),
    ],
)
def test_a_request_that_cannot_succeed_is_not_retried(_binance_transport, exc):
    # Another attempt cannot fix a malformed URL, proxy URL or redirect loop;
    # they used to be retried like a dropped connection (6 s of backoff each).
    scripted = _Scripted([exc])
    _binance_transport.setattr(bn.requests, "get", scripted)

    with pytest.raises(type(exc)):
        _klines()
    assert scripted.calls == 1


@pytest.mark.unit
def test_a_certificate_failure_is_still_retried(_binance_transport):
    # Behind a proxy an SSL error is as transient as a reset (the evening of
    # 2026-11-29 had both).
    scripted = _Scripted([
        requests.exceptions.SSLError("EOF occurred in violation of protocol"),
        _Resp(text="[[1]]", json_data=[[1]]),
    ])
    _binance_transport.setattr(bn.requests, "get", scripted)

    assert _klines() == [[1]]
    assert scripted.calls == 2


@pytest.mark.unit
def test_shared_session_carries_no_cookies_between_calls(monkeypatch):
    set_config({"binance_http_keepalive": True, "binance_http_retries": 0})
    seen = []

    class _Session:
        def __init__(self):
            self.cookies = requests.cookies.RequestsCookieJar()

        def get(self, url, **kwargs):
            seen.append(dict(self.cookies.items()))
            self.cookies.set("fapi", "tracked")
            return _Resp(text="[[1]]", json_data=[[1]])

    session = _Session()
    monkeypatch.setattr(bn, "get_shared_binance_session", lambda: session)
    try:
        assert _klines() == [[1]]
        assert _klines() == [[1]]
    finally:
        reset_config()
    # A one-shot request never echoes a cookie; the shared session must not
    # either, from its second call on.
    assert seen == [{}, {}]


@pytest.mark.unit
def test_router_names_the_transport_cause_instead_of_blaming_the_symbol(monkeypatch):
    # Optional category: the sentinel carries the cause. Core category: the
    # ledger event carries it and the error is raised.
    cause = VendorTransportError(
        "Binance unreachable for NVDAUSDT after 2 retries (3 attempts); last attempt: "
        "HTTPSConnectionPool(host='fapi.binance.com', port=443): Read timed out. "
        "(read timeout=10)"
    )

    def raise_cause(*_a, **_k):
        raise cause

    monkeypatch.setitem(
        interface.VENDOR_METHODS, "get_binance_funding_rate", {"binance": raise_cause},
    )
    set_config({"data_vendors": {"binance_perp": "binance"}})
    quality.ensure_run_context()
    out = interface.route_to_vendor("get_binance_funding_rate", "NVDAUSDT")

    assert out.startswith("DATA_UNAVAILABLE: optional binance_perp could not be retrieved")
    assert "Read timed out. (read timeout=10)" in out
    assert "may be invalid, delisted" not in out
    events = quality.snapshot_quality()
    assert [e["kind"] for e in events] == [quality.KIND_OPTIONAL_UNAVAILABLE]
    assert "Read timed out" in events[0]["detail"]

    monkeypatch.setitem(interface.VENDOR_METHODS, "get_news", {"yfinance": raise_cause})
    set_config({"data_vendors": {"news_data": "yfinance"}})
    with pytest.raises(VendorTransportError):
        interface.route_to_vendor("get_news", "NVDAUSDT", _START, _END)
    events = quality.snapshot_quality()
    assert events[-1]["kind"] == quality.KIND_CORE_ERROR
    assert "Read timed out. (read timeout=10)" in events[-1]["detail"]


# --------------------------------------------------------------------------- #
# yialpha/dataflows/quality.py: recovery is ordered
# --------------------------------------------------------------------------- #

def _summarise():
    return quality.summarize_quality(
        quality.snapshot_quality(), quality.snapshot_core_successes(),
    )


def _classify():
    return quality.classify_quality(
        quality.snapshot_quality(), quality.snapshot_core_successes(),
    )


@pytest.mark.unit
def test_only_a_later_success_recovers_a_hard_error():
    # Until 2026-12-13 "recovered" was set membership: one success of a method
    # un-counted every sentinel of that method in the run, before or after
    # it. A vendor that started failing mid-run — raising, hence core_error —
    # left no count and no banner.
    quality.ensure_run_context()
    quality.record_success("get_news")  # the prefetch, first
    quality.record_sentinel("get_news", quality.KIND_CORE_ERROR, "rate-limited later")
    quality.record_sentinel("get_news", quality.KIND_CORE_ERROR, "still limited")

    assert _summarise()["core_sentinel_count"] == 2
    assert _summarise()["core_error_count"] == 2
    # News is not a critical category, so the tier is auxiliary — but the
    # misses are listed, neither forgiven nor silent.
    assert _classify()["auxiliary_degraded"] == ["get_news(core_error)", "get_news(core_error)"]

    # The shape the rule exists for is unchanged: an error, then the corrected
    # call that got the data.
    quality.reset_quality()
    quality.ensure_run_context()
    quality.record_sentinel("get_news", quality.KIND_CORE_ERROR, "bad argument")
    quality.record_success("get_news")

    assert _summarise()["core_sentinel_count"] == 0
    assert _classify()["auxiliary_degraded"] == ["get_news(core_error) (recovered)"]

    # An error AFTER that success is a new failure, visible again.
    quality.record_sentinel("get_news", quality.KIND_CORE_ERROR, "rate-limited")

    assert _summarise()["core_sentinel_count"] == 1
    assert _classify()["auxiliary_degraded"] == [
        "get_news(core_error) (recovered)", "get_news(core_error)",
    ]


@pytest.mark.unit
def test_an_emptier_window_after_a_success_is_not_an_outage():
    # Analysts ask the same tool for several windows. A second, narrower
    # window that comes back empty after a first one that had data is the
    # vendor answering, not failing — counted, it made every such run
    # DEGRADED (review, 2026-12-13). So no_data keeps the membership rule.
    quality.ensure_run_context()
    quality.record_success("get_news")  # a week of stories
    quality.record_sentinel("get_news", quality.KIND_NO_DATA, "nothing on that one day")

    assert _summarise()["core_sentinel_count"] == 0
    assert _classify()["auxiliary_degraded"] == ["get_news(no_data) (recovered)"]


@pytest.mark.unit
def test_a_plain_success_set_still_means_membership():
    # Hand-built evidence and older callers pass a set: it says which bases
    # served, not when, and keeps the rule the existing pins were written for.
    quality.ensure_run_context()
    quality.record_success("get_news")
    quality.record_sentinel("get_news", quality.KIND_CORE_ERROR, "later outage")
    events = quality.snapshot_quality()

    assert quality.summarize_quality(events, {"get_news"})["core_sentinel_count"] == 0
    assert quality.summarize_quality(events, set())["core_sentinel_count"] == 1
    # The snapshot itself still reads as the set of bases that served.
    assert quality.snapshot_core_successes() == {"get_news"}
    assert quality.snapshot_core_successes() != {"get_news", "get_stock_data"}
    assert set(quality.snapshot_core_successes()) == {"get_news"}
    assert "get_news" in quality.snapshot_core_successes()
    assert len(quality.snapshot_core_successes()) == 1
    assert quality.is_data_vacuum(events, quality.snapshot_core_successes()) is False


@pytest.mark.unit
def test_a_vendor_that_starts_failing_mid_run_is_visible(monkeypatch):
    calls = []

    def flaky(ticker, start_date, end_date):
        calls.append(ticker)
        if len(calls) == 1:
            return "NEWS"
        raise RuntimeError("rate-limited: the vendor refused the second call")

    monkeypatch.setitem(interface.VENDOR_METHODS, "get_news", {"yfinance": flaky})
    set_config({"data_vendors": {"news_data": "yfinance"}})
    quality.ensure_run_context()

    assert interface.route_to_vendor("get_news", "NVDA", _START, _END) == "NEWS"
    with pytest.raises(RuntimeError, match="rate-limited"):
        interface.route_to_vendor("get_news", "TSLA", _START, _END)
    summary = _summarise()
    assert summary["core_ok_count"] == 1  # the first call did serve data…
    assert summary["core_sentinel_count"] == 1  # …and the second one's miss still counts


# --------------------------------------------------------------------------- #
# yialpha/graph/trading_graph.py: the decision-time price miss reaches the log
# --------------------------------------------------------------------------- #

_PERP_STATE = {
    "company_of_interest": "BTCUSDT",
    "trade_date": _DAY,
    "market_report": "m", "sentiment_report": "s", "news_report": "n",
    "fundamentals_report": "f",
    "investment_debate_state": dict.fromkeys(
        ("bull_history", "bear_history", "history", "current_response", "judge_decision"), "",
    ),
    "trader_investment_plan": "t",
    "risk_debate_state": dict.fromkeys(
        ("aggressive_history", "conservative_history", "neutral_history", "history", "judge_decision"), "",
    ),
    "investment_plan": "i",
    "final_trade_decision": "d",
    "pm_rating": "Buy",
    "asset_type": "crypto_perp",
}


@pytest.mark.unit
def test_the_fallback_price_loaders_sentinel_reaches_the_state_log(tmp_path, monkeypatch):
    # The quality block used to be taken BEFORE the fallback price loader ran,
    # and the loader can record a core sentinel of its own (a perp whose
    # decision-time price load failed). That sentinel went into a fresh list
    # for the NEXT run and never into this run's block: the log read clean
    # and run_robust saw 0.
    from yialpha.graph.trading_graph import YiAlphaGraph

    graph = YiAlphaGraph.__new__(YiAlphaGraph)
    graph.ticker = "BTCUSDT"
    graph.log_states_dict = {}
    object.__setattr__(graph, "config", {"results_dir": str(tmp_path / "results")})
    quality.ensure_run_context()
    quality.record_success("get_binance_klines", qualifier="last")  # the analysts' book

    def loader_fails(ticker, trade_date, asset_type="stock"):
        # What the real loader records on that failure.
        quality.record_sentinel(
            "get_binance_klines", quality.KIND_CORE_ERROR, f"{ticker}: overlay price/ATR unavailable",
        )
        return (None, None)

    monkeypatch.setattr(graph, "_latest_close_and_atr", loader_fails)

    graph._log_state(_DAY, dict(_PERP_STATE), asset_type="crypto_perp")

    log_path = (
        tmp_path / "results" / "BTCUSDT" / "YiAlphaStrategy_logs"
        / f"full_states_log_{_DAY}_perp.json"
    )
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["price_at_decision"] is None
    assert data["price_at_decision_basis"] == "unavailable"
    block = data["data_quality"]
    assert block["core_sentinel_count"] == 1
    assert block["core_error_count"] == 1
    assert block["sentinels"][0]["method"] == "get_binance_klines"
    assert block["sentinels"][0]["kind"] == "core_error"
    # Nothing of this run leaks into the next one's context.
    assert quality.snapshot_quality() == []


# --------------------------------------------------------------------------- #
# yialpha/dataflows/binance_rate_limiter.py: a garbage ceiling keeps the default
# --------------------------------------------------------------------------- #

@pytest.mark.unit
@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, 2400),
        (0, 2400),
        ("", 2400),
        (3000, 3000),
        ("1500", 1500),
        (-1, 2400),
        (-5000, 2400),
        ("abc", 2400),
        (12.5, 12),
    ],
)
def test_a_weight_threshold_that_is_not_a_positive_integer_keeps_the_default(
    monkeypatch, caplog, configured, expected
):
    # A negative number used to become a ceiling of 1 (back off on any observed
    # weight); a non-number raised out of the first Binance call.
    from yialpha.dataflows import binance_rate_limiter as limiter_module

    set_config({"binance_weight_threshold": configured})
    limiter_module.reset_for_test()
    try:
        limit = limiter_module.get_binance_weight_limiter("fapi")._limit
    finally:
        reset_config()
        limiter_module.reset_for_test()
    assert limit == expected
    warned = "Invalid binance_weight_threshold" in caplog.text
    assert warned is (expected in (2400,) and configured not in (None, 0, ""))


# --------------------------------------------------------------------------- #
# yialpha/dataflows/utils.py: a device name is not a path component anywhere
# --------------------------------------------------------------------------- #

@pytest.mark.unit
@pytest.mark.parametrize(
    "value", ["NUL", "nul", "CON", "PRN", "AUX", "COM1", "LPT9", "NUL.USDT", "COM1.TXT", "aux.b"]
)
def test_a_windows_device_name_cannot_be_a_ticker_path_component(value):
    # It passes the character test and still cannot name a directory on
    # Windows, so the run was paid for and failed when the report directory
    # was created. `serialized_run` and the bundle call this without the
    # market gate in front of them.
    from yialpha.dataflows.utils import safe_ticker_component

    with pytest.raises(ValueError, match="reserved Windows device name"):
        safe_ticker_component(value)


@pytest.mark.unit
@pytest.mark.parametrize("value", ["AAPL", "3M", "BF-B", "BRK.B", "COM10", "COM1X", "LPT0", "AUXX", "NVDAUSDT"])
def test_ordinary_tickers_still_pass_the_path_component_check(value):
    from yialpha.dataflows.utils import safe_ticker_component

    assert safe_ticker_component(value) == value


@pytest.mark.unit
def test_the_source_limit_verdict_does_not_depend_on_the_vendor_order(monkeypatch):
    # The default news chain is yfinance, then Alpha Vantage. For a past date
    # yfinance says the window lies beyond its feed; a key whose plan includes
    # the news endpoint then answers an empty feed. The empty feed used to
    # overwrite the first answer, and the chain was recorded as a core miss —
    # the Monday run went back to three attempts.
    def beyond_the_feed(ticker, start_date, end_date):
        raise SourceWindowUnavailableError(ticker, ticker, "feed reaches back one day")

    def empty_feed(ticker, start_date, end_date):
        raise NoMarketDataError(ticker, ticker, "no items in the feed")

    for chain in ("yfinance,alpha_vantage", "alpha_vantage,yfinance"):
        set_config({"data_vendors": {"news_data": chain}})
        monkeypatch.setitem(
            interface.VENDOR_METHODS, "get_news",
            {"yfinance": beyond_the_feed, "alpha_vantage": empty_feed},
        )
        quality.ensure_run_context()

        out = interface.route_to_vendor("get_news", "NVDA", _START, _END)

        assert "The source does not look back that far" in out
        assert "feed reaches back one day" in out
        summary = quality.summarize_quality(
            quality.snapshot_quality(), quality.snapshot_core_successes(),
        )
        assert summary["core_sentinel_count"] == 0
        assert summary["source_limit_count"] == 1
        quality.reset_quality()

    # A plain empty feed from every vendor is still the ordinary core miss.
    monkeypatch.setitem(
        interface.VENDOR_METHODS, "get_news",
        {"yfinance": empty_feed, "alpha_vantage": empty_feed},
    )
    set_config({"data_vendors": {"news_data": "yfinance,alpha_vantage"}})
    quality.ensure_run_context()
    interface.route_to_vendor("get_news", "NVDA", _START, _END)
    summary = quality.summarize_quality(
        quality.snapshot_quality(), quality.snapshot_core_successes(),
    )
    assert summary["core_sentinel_count"] == 1
    assert summary["source_limit_count"] == 0


# --------------------------------------------------------------------------- #
# yialpha/batch/locks.py: a dead holder is named as stale
# --------------------------------------------------------------------------- #

@pytest.mark.unit
def test_a_holder_killed_while_holding_the_lock_is_reported_as_stale(tmp_path):
    # The orchestrator's watchdog kills the whole process tree, so ``__exit__``
    # never runs and the holder sidecar stays. The next waiter's warning and
    # timeout used to cite that dead PID as the holder.
    from yialpha.batch import locks

    # Far above any PID Windows hands out: nothing can run there.
    gone_pid = 2147483646
    lock_dir = tmp_path / ".run_locks"
    lock_dir.mkdir()
    lock = locks.FileLock(
        lock_dir / "AAPL-0123456789abcdef01234567",
        label="AAPL 2026-01-01", timeout_s=1.0,
    )
    host = socket.gethostname()

    def holder_for(pid: int) -> str:
        Path(str(lock._path) + ".holder").write_text(
            f"pid={pid} host={host} started=2026-01-01T00:00:00 label=AAPL 2026-01-01\n",
            encoding="utf-8",
        )
        return lock._describe_holder()

    assert locks._pid_exists(os.getpid()) is True
    assert locks._pid_exists(gone_pid) is False
    assert "stale" not in holder_for(os.getpid())          # this process: alive
    assert "stale" in holder_for(gone_pid)               # nothing runs there
    # Another machine's holder cannot be checked here: reported as written.
    Path(str(lock._path) + ".holder").write_text("pid=1 host=elsewhere label=x", encoding="utf-8")
    assert lock._describe_holder() == "pid=1 host=elsewhere label=x"


@pytest.mark.unit
def test_child_launch_guard_accepts_a_path_as_the_command(_hermetic_children):
    # ``subprocess.Popen(Path(...))`` is a valid call; the guard's helper
    # iterated it and raised TypeError instead of judging it.
    scripts = rr._PROJECT_ROOT / "scripts"
    assert "stub the child launch" in _hermetic_children.reason(scripts / "run_robust.py", None)
    assert _hermetic_children.reason(scripts / "trade_ticket.py", None) == ""
