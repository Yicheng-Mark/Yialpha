"""HTTP contract and browser security-header tests for the local Web UI."""

import json
import time
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from web import runner, store
from web.app import app


@pytest.fixture
def client(monkeypatch, logs_root):
    monkeypatch.setattr(runner, "registry", runner.TaskRegistry())
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.unit
def test_all_responses_include_strict_script_csp(client):
    response = client.get("/")
    assert response.status_code == 200
    policy = response.headers["content-security-policy"]
    assert "script-src 'self'" in policy
    assert "'unsafe-inline'" not in policy.split("script-src", 1)[1].split(";", 1)[0]
    for directive in (
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
    ):
        assert directive in policy


@pytest.mark.unit
def test_analyze_accepts_crypto_spot(client, monkeypatch):
    observed = {}

    async def fake_spawn(ticker, analysis_date, asset_type, language):
        observed.update(
            ticker=ticker,
            date=analysis_date,
            asset_type=asset_type,
            language=language,
        )
        task_id = "test-task"
        runner.registry.tasks[task_id] = runner.TaskState(
            task_id=task_id,
            ticker=ticker,
            date=analysis_date,
            asset_type=asset_type,
            started_at=time.time(),
            language=language,
        )
        return task_id

    monkeypatch.setattr(runner, "spawn", fake_spawn)
    response = client.post(
        "/api/analyze",
        json={
            "ticker": "BTCUSDT",
            "date": date.today().isoformat(),
            "asset_type": "crypto_spot",
            "language": "zh",
        },
    )
    assert response.status_code == 200
    assert response.json()["task_id"] == "test-task"
    assert observed["asset_type"] == "crypto_spot"


@pytest.mark.unit
def test_analyze_rejects_future_date_before_spawn(client, monkeypatch):
    async def fail_if_called(*args, **kwargs):
        raise AssertionError("future-dated request reached process spawn")

    monkeypatch.setattr(runner, "spawn", fail_if_called)
    response = client.post(
        "/api/analyze",
        json={
            "ticker": "AAPL",
            "date": (date.today() + timedelta(days=1)).isoformat(),
            "asset_type": "stock",
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "analysis date cannot be in the future"


@pytest.mark.unit
def test_analyze_rejects_non_padded_date_before_spawn(client, monkeypatch):
    """Round-11: bare strptime accepts "2026-9-1" but run_robust's own --date
    guard exits 2 on it — a task accepted here would flip to error seconds
    later in the subprocess. The endpoint must reject what the child rejects
    (strftime round-trip, zero-padded ISO only)."""
    async def fail_if_called(*args, **kwargs):
        raise AssertionError("non-padded date reached process spawn")

    monkeypatch.setattr(runner, "spawn", fail_if_called)
    response = client.post(
        "/api/analyze",
        json={"ticker": "AAPL", "date": "2026-9-1", "asset_type": "stock"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "bad date: '2026-9-1'"


@pytest.mark.unit
def test_analyze_accepts_zero_padded_past_date(client, monkeypatch):
    """The round-trip must not over-reject: a zero-padded ISO date the child
    accepts still reaches spawn unchanged."""
    observed = {}

    async def fake_spawn(ticker, analysis_date, asset_type, language):
        observed["date"] = analysis_date
        task_id = "padded-task"
        runner.registry.tasks[task_id] = runner.TaskState(
            task_id=task_id,
            ticker=ticker,
            date=analysis_date,
            asset_type=asset_type,
            started_at=time.time(),
            language=language,
        )
        return task_id

    monkeypatch.setattr(runner, "spawn", fake_spawn)
    response = client.post(
        "/api/analyze",
        json={"ticker": "AAPL", "date": "2026-09-01", "asset_type": "stock"},
    )
    assert response.status_code == 200
    assert response.json()["task_id"] == "padded-task"
    assert observed["date"] == "2026-09-01"


@pytest.mark.unit
def test_reports_root_created_on_startup_not_import(monkeypatch, tmp_path):
    """The reports-root mkdir runs at app startup (lifespan), never at import.

    Importing web.app used to create the directory as an import side effect;
    now only entering the app's lifespan does (and it honors a monkeypatched
    store.REPORTS_ROOT, proving the call reads the attribute at startup time).
    """
    target = tmp_path / "reports-root"
    monkeypatch.setattr(store, "REPORTS_ROOT", target)
    # The startup run-lock probe reads the logs root at the same moment.
    monkeypatch.setattr(store, "LOGS_ROOT", tmp_path / "logs")
    assert not target.exists()
    with TestClient(app):
        assert target.is_dir()


def _write_state_log(root, ticker: str, day: str, rating_word: str) -> None:
    d = root / ticker / "YiAlphaStrategy_logs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"full_states_log_{day}.json").write_text(
        json.dumps({"final_trade_decision": f"**Rating**: {rating_word}"}),
        encoding="utf-8",
    )


@pytest.mark.unit
def test_api_compare_returns_empty_when_no_logs(client, monkeypatch, tmp_path):
    monkeypatch.setattr(store, "LOGS_ROOT", tmp_path)
    response = client.get("/api/compare")
    assert response.status_code == 200
    assert response.json() == {"tickers": []}


@pytest.mark.unit
def test_api_compare_aggregates_rating_series(client, monkeypatch, tmp_path):
    _write_state_log(tmp_path, "AAPL", "2026-06-01", "Buy")
    _write_state_log(tmp_path, "AAPL", "2026-06-02", "Hold")
    _write_state_log(tmp_path, "MSFT", "2026-06-01", "Sell")
    monkeypatch.setattr(store, "LOGS_ROOT", tmp_path)
    response = client.get("/api/compare")
    assert response.status_code == 200
    got = {e["ticker"]: e["date_ratings"] for e in response.json()["tickers"]}
    assert got["AAPL"] == [
        {"date": "2026-06-01", "rating": "Buy"},
        {"date": "2026-06-02", "rating": "Hold"},
    ]
    assert got["MSFT"] == [{"date": "2026-06-01", "rating": "Sell"}]


@pytest.mark.unit
def test_api_compare_skips_ticker_with_only_unreadable_logs(client, monkeypatch, tmp_path):
    _write_state_log(tmp_path, "AAPL", "2026-06-01", "Buy")
    bad = tmp_path / "CRASH" / "YiAlphaStrategy_logs"
    bad.mkdir(parents=True)
    (bad / "full_states_log_2026-06-01.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(store, "LOGS_ROOT", tmp_path)
    response = client.get("/api/compare")
    assert response.status_code == 200
    tickers = [e["ticker"] for e in response.json()["tickers"]]
    assert tickers == ["AAPL"]


# --------------------------------------------------------------------------- #
# DNS-rebinding defense: Host header allowlist middleware
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_evil_host_header_gets_403(client):
    """A rebinding domain resolving to 127.0.0.1 must not be served — the
    browser would treat the cross-origin page as same-origin and could drive
    POST /api/analyze (LLM spend) or read positions/reports."""
    response = client.get("/", headers={"Host": "evil.example.com"})
    assert response.status_code == 403


@pytest.mark.unit
def test_analyze_post_with_evil_host_never_reaches_spawn(client, monkeypatch):
    async def fail_if_called(*args, **kwargs):
        raise AssertionError("rebinding request reached process spawn")

    monkeypatch.setattr(runner, "spawn", fail_if_called)
    response = client.post(
        "/api/analyze",
        json={"ticker": "AAPL", "date": date.today().isoformat()},
        headers={"Host": "evil.example.com"},
    )
    assert response.status_code == 403


@pytest.mark.unit
def test_loopback_host_headers_are_allowed(client):
    for host in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000",
                 "127.0.0.1", "localhost", "::1", "LOCALHOST:8000"):
        response = client.get("/", headers={"Host": host})
        assert response.status_code == 200, f"loopback Host {host!r} rejected"


@pytest.mark.unit
def test_testclient_default_host_is_allowed(client):
    # Starlette's TestClient sends Host: testserver; the suite must keep
    # exercising the real middleware rather than bypassing it.
    assert client.get("/").status_code == 200


@pytest.mark.unit
def test_missing_host_header_rejected(client):
    response = client.get("/", headers={"Host": ""})
    assert response.status_code == 403


@pytest.mark.unit
def test_extra_allowed_hosts_via_env(client, monkeypatch):
    monkeypatch.setenv("YIALPHA_WEB_ALLOWED_HOSTS", "lan.example.com, other.example.net")
    assert client.get("/", headers={"Host": "lan.example.com"}).status_code == 200
    assert client.get(
        "/", headers={"Host": "other.example.net:9999"}).status_code == 200
    monkeypatch.delenv("YIALPHA_WEB_ALLOWED_HOSTS")
    # Env read per request: removing it closes the hole again immediately.
    assert client.get("/", headers={"Host": "lan.example.com"}).status_code == 403


def test_validate_date_accepts_venue_suffixed_keys():
    """Round-5 venue split: store yields date keys like 2026-09-19_perp; the
    path validator must accept them (the plain %Y-%m-%d strptime rejected
    them and every perp/spot history click 404'd)."""
    import pytest as _pytest
    from fastapi import HTTPException

    from web.app import _validate_date

    assert _validate_date("2026-09-19") == "2026-09-19"
    assert _validate_date("2026-09-19_perp") == "2026-09-19_perp"
    assert _validate_date("2026-09-19_spot") == "2026-09-19_spot"
    with _pytest.raises(HTTPException) as bad:
        _validate_date("2026-09-19_spotx")
    assert bad.value.status_code == 404
    with _pytest.raises(HTTPException) as bad2:
        _validate_date("not-a-date")
    assert bad2.value.status_code == 404
