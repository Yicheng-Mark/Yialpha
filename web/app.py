#!/usr/bin/env python
"""FastAPI web UI for YiAlpha: browse past analyses + submit new ones.

MUST run from the project root (the dir containing ``.env``, ``yialpha/``,
``scripts/``). ``yialpha/__init__.py`` loads ``.env`` via
``load_dotenv(usecwd=True)``, so running from elsewhere leaves the LLM
provider key and the SOCKS5 proxy unset — the spawned ``run_robust``
subprocess inherits this env and would then be unable to reach the LLM
endpoint or yfinance. A cwd check at import time refuses to start otherwise.

Start (from the project root):

    python web/app.py
    # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path

# Windows console is GBK (cp936); printing ✅/❌ would raise UnicodeEncodeError.
# Reconfigure before anything logs.
for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(AttributeError, ValueError):
        reconfigure = _stream.reconfigure  # type: ignore[union-attr]
        reconfigure(encoding="utf-8", errors="replace")

# Make the project root importable when launched as a script
# (``python web/app.py`` puts web/ on sys.path, not its parent). ``web`` is not
# in [tool.setuptools.packages.find], so it is not picked up by an editable
# install — this bootstrap is what makes ``from web import ...`` resolve.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from yialpha.logging_config import setup_logging  # noqa: E402

setup_logging()

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import (  # noqa: E402
    FileResponse,
    JSONResponse,
    RedirectResponse,
)
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402

from web import health, runner, store  # noqa: E402
from yialpha.cli.utils import (  # noqa: E402
    is_canonical_ymd,
    is_valid_ticker_input,
    normalize_ticker_symbol,
)
from yialpha.dataflows.utils import safe_ticker_component  # noqa: E402

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _assert_cwd_is_project_root() -> None:
    """Refuse to start unless cwd is the project root (see module docstring)."""
    cwd = Path.cwd()
    missing = []
    if not (cwd / "yialpha").is_dir():
        missing.append("yialpha/")
    if not (cwd / "scripts" / "run_robust.py").is_file():
        missing.append("scripts/run_robust.py")
    if missing:
        sys.stderr.write(
            "\nERROR: web/app.py must run from the YiAlpha project root.\n"
            f"  cwd     = {cwd}\n"
            f"  missing = {', '.join(missing)}\n"
            "  yialpha/__init__.py loads .env via load_dotenv(usecwd=True); "
            "running elsewhere leaves the LLM key / proxy unset.\n"
            "  → cd into the project root, then: python web/app.py\n\n"
        )
        sys.exit(2)


_assert_cwd_is_project_root()


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Startup/shutdown lifecycle.

    On startup, clear any stale busy slot left by a previous process that
    crashed mid-analysis. Fail-closed: we do NOT reattach to or trust an
    orphaned ``run_robust`` subprocess — its PID is lost with the old process.
    The orphan writes its result to disk and exits naturally.

    It is not forgotten either (round-18): BEFORE the reset the batch
    runner's run locks are probed. One that cannot be acquired with a zero
    timeout belongs to an analysis another process is still running — the one
    the previous server process started. The registry keeps those as orphan
    runs and ``POST /api/analyze`` answers 409 for that same ticker + date
    until the lock frees (another ticker or date is not held back); each
    submit re-probes (``runner.refresh_orphan_runs``). Freeing the slot
    blindly started the SAME ticker + date a second time: two orchestrators
    ran, and billed, one analysis.
    """
    # Create the /reports mount root at startup (not import) so importing this
    # module — e.g. from the test suite — has no filesystem side effect. The
    # mount below skips StaticFiles' existence check until first request, by
    # which point this has run (run_robust also creates the dir lazily).
    store.REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    orphans = runner.refresh_orphan_runs()
    runner.registry.reset()
    runner.registry.set_orphan_runs(orphans)
    yield


app = FastAPI(title="YiAlpha Web", version="0.1.0", lifespan=_lifespan)

_CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data:",
        "font-src 'self'",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "form-action 'self'",
    )
)


def _with_security_headers(response):
    """Stamp the defense-in-depth browser restrictions onto ``response``."""
    response.headers["Content-Security-Policy"] = _CONTENT_SECURITY_POLICY
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.middleware("http")
async def add_security_headers(request, call_next):
    """Apply defense-in-depth browser restrictions to every response."""
    return _with_security_headers(await call_next(request))


@app.exception_handler(Exception)
async def _server_error_with_security_headers(_request, _exc):
    """A 500 carries the same restrictions as every other response (round-18).

    ``add_security_headers`` is a user middleware, so it sits INSIDE
    ``ServerErrorMiddleware``: the plain-text 500 that middleware builds for
    an unhandled exception never passed through it and was the one response
    without CSP / nosniff / Referrer-Policy. A handler registered for
    ``Exception`` is handed to ``ServerErrorMiddleware`` (the outermost
    layer) and so has to stamp the headers itself. The exception itself is
    logged by the server and never reflected to the browser.
    """
    return _with_security_headers(
        JSONResponse(status_code=500, content={"detail": "internal server error"})
    )


# Hostnames the loopback-bound server trusts in the ``Host`` header. The
# ``testserver`` entry is what Starlette's TestClient sends, so the test
# suite exercises the same middleware the production server runs.
_TRUSTED_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})
_EXTRA_ALLOWED_HOSTS_ENV = "YIALPHA_WEB_ALLOWED_HOSTS"


_HOST_PORT_SUFFIX_RE = re.compile(r":[0-9]*")  # optional ":" + *DIGIT (RFC 3986 port)


def _hostname_of(host_header: str) -> str:
    """Extract the bare hostname from a ``Host`` header value (port stripped,
    IPv6 brackets removed), lowercased. Compares hostname-only so the check is
    port-agnostic (the dev server's port may differ between invocations).

    Strict on purpose (round-16) — returns ``""`` (matches nothing) for any
    value that is not ``host[:port]`` or ``[v6][:port]``. The old parser kept
    whatever preceded the first ``]`` / ``:`` (or the whole value), so
    ``[::1]evil.com`` → ``::1``, ``[::1`` → ``::1`` and
    ``127.0.0.1:80@evil.com`` → ``127.0.0.1`` all read as loopback: a
    malformed header failed OPEN against an allowlist whose job is to fail
    closed. ``Host`` carries no userinfo, so ``@`` is never legal, and a bare
    unbracketed IPv6 literal (``::1``) is kept for the TestClient-era
    spellings the suite pins.
    """
    host = host_header.strip().lower()
    if not host:
        return ""
    if host.startswith("["):                     # [::1]:8000
        end = host.find("]")
        if end == -1:
            return ""                             # unterminated bracket
        hostname, rest = host[1:end], host[end + 1:]
        if ":" not in hostname:
            return ""                             # brackets are for IPv6 only
    elif "@" in host:
        return ""                                 # "127.0.0.1:80@evil.com"
    elif host.count(":") == 1:                    # host:port (single colon)
        hostname, port = host.rsplit(":", 1)
        rest = f":{port}"
    else:
        hostname, rest = host, ""                 # bare name or bare ::1
    # Only an optional (possibly empty) numeric port may follow the host, and
    # a hostname never contains whitespace.
    if not hostname or any(ch.isspace() for ch in hostname):
        return ""
    if rest and not _HOST_PORT_SUFFIX_RE.fullmatch(rest):
        return ""
    return hostname


def _allowed_hostnames() -> frozenset[str]:
    """Trusted hostnames plus any operator/test-injected extras.

    DNS-rebinding defense: the app binds 127.0.0.1, but a rebinding attack
    points ``evil.example.com`` at the victim's loopback — the browser then
    considers those cross-origin requests same-origin and will happily drive
    ``POST /api/analyze`` (spending the configured LLM key) or read positions
    and reports. Only requests whose Host header's hostname is a loopback
    alias (or an explicit ``YIALPHA_WEB_ALLOWED_HOSTS`` entry — comma-
    separated, for reverse proxies or tests) are served; everything else gets
    403. Read per request so environment changes take effect without a
    process restart in tests.

    A malformed entry normalizes to ``""`` and is dropped, never added: the
    empty hostname is what a value-less ``Host:`` header yields, so adding it
    would fail the whole guard open for one operator typo.
    """
    hosts = set(_TRUSTED_HOSTNAMES)
    for name in os.environ.get(_EXTRA_ALLOWED_HOSTS_ENV, "").split(","):
        name = name.strip().lower()
        parsed = _hostname_of(name) if name else ""
        if parsed:
            hosts.add(parsed)
    return frozenset(hosts)


@app.middleware("http")
async def verify_host_header(request, call_next):
    """Reject requests whose Host header does not name this local server.

    This middleware is the outermost one (registered last), so its 403 never
    passes through ``add_security_headers`` — a rejected request used to be
    the only response without CSP / nosniff (round-16). Stamp them here.
    """
    hostname = _hostname_of(request.headers.get("host", ""))
    if hostname not in _allowed_hostnames():
        return _with_security_headers(
            JSONResponse(
                status_code=403,
                content={"detail": f"untrusted Host header: {hostname!r}"},
            )
        )
    return await call_next(request)


app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

# Serve the on-disk report tree read-only so the detail view's "download
# complete_report.md" links resolve. StaticFiles rejects ".." traversal, and
# html=False (default) returns 404 for directory requests — direct file paths
# only, no directory listing. check_dir=False: the dir may not exist yet on a
# fresh install with no runs; _lifespan creates it at startup (import must stay
# side-effect free).
app.mount(
    "/reports",
    StaticFiles(directory=str(store.REPORTS_ROOT), check_dir=False),
    name="reports",
)


def _validate_path_ticker(ticker: str) -> str:
    """Validate a path-parameter ticker; raise 404 on anything unsafe."""
    try:
        return safe_ticker_component(ticker)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"unknown ticker: {ticker!r}") from None


def _validate_date(date: str) -> str:
    """Validate a path-parameter date; raise 404 on a malformed value.

    Accepts the venue-suffixed date keys the store yields since the
    perp/spot file split (``2026-09-19_perp`` / ``_spot``) — the plain
    ``%Y-%m-%d`` parse rejected them and every history click on a crypto
    venue run 404'd ("unconverted data remains: _perp"). The suffix
    vocabulary mirrors ``web/store._DATE_RE`` exactly.
    """
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:_perp|_spot)?", date):
        raise HTTPException(status_code=404, detail=f"bad date: {date!r}")
    return date


_VENUE_QUOTE_SUFFIXES = ("USDT", "USDC")


def _is_venue_contract_symbol(ticker: str) -> bool:
    """A Binance contract symbol in compact form: dashes removed, it ends in
    USDT/USDC (``NVDAUSDT``, ``PEPE-USDC``) — the undashed test
    ``cli.utils.detect_asset_type`` applies to classify a symbol as crypto.
    The Yahoo spot spellings (``BTC-USD``, ``BTCUSD``) end in USD and stay
    allowed.
    """
    return ticker.replace("-", "").endswith(_VENUE_QUOTE_SUFFIXES)


def _orphan_note(orphans: dict[str, str | None]) -> str:
    """What runs in another process, for the 404 of a task this process never
    knew (the tab of a run the previous server process started)."""
    tickers = sorted({name for name in orphans.values() if name})
    if not tickers:
        return "an analysis started in another process is still running"
    if len(tickers) == 1:
        return f"an analysis of {tickers[0]} started in another process is still running"
    return f"analyses of {', '.join(tickers)} started in another process are still running"


class AnalyzeReq(BaseModel):
    ticker: str
    date: str
    asset_type: str = "auto"
    # UI language ("en" | "zh"); routed to run_robust via YIALPHA_OUTPUT_LANGUAGE
    # so the existing get_language_instruction() localizes the agent reports.
    language: str = "en"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(_STATIC_DIR / "index.html"))


@app.get("/favicon.ico")
def favicon_ico() -> RedirectResponse:
    """Legacy favicon path.

    Some browser surfaces (tab icon refresh, bookmarks) request /favicon.ico
    regardless of the ``<link rel="icon">`` SVG; redirect them to it instead
    of 404-ing. Takes effect on the next server start (routes load once).
    """
    return RedirectResponse(url="/static/favicon.svg", status_code=302)


@app.get("/api/tickers")
def api_tickers():
    return {"tickers": store.list_tickers()}


@app.get("/api/tickers/{ticker}/runs")
def api_runs(ticker: str):
    t = _validate_path_ticker(ticker)
    return store.list_runs(t)


@app.get("/api/tickers/{ticker}/runs/{date}")
def api_run(ticker: str, date: str):
    t = _validate_path_ticker(ticker)
    d = _validate_date(date)
    run = store.load_run(t, d)
    if run is None:
        raise HTTPException(status_code=404, detail=f"no run for {t} on {d}")
    return run


@app.get("/api/compare")
def api_compare():
    """Per-ticker rating series for the compare view (single disk scan)."""
    return store.list_compare()


@app.get("/api/accuracy")
def api_accuracy():
    """Rating↔outcome accuracy report (serves the verify-history artifact).

    The scoring itself fetches per-record forward prices — that belongs in the
    CLI (``yialpha verify-history``), not inside a request handler. This
    endpoint serves the artifact it wrote; ``available=false`` + the hint is
    the honest answer until the operator runs it.
    """
    return store.load_accuracy_report()


@app.get("/api/runs/{run_id}/predictions")
def api_run_predictions(run_id: str):
    """Blind analyst predictions recorded for one ledger run (read-only)."""
    payload = store.load_run_predictions(run_id)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"no recorded run {run_id}")
    return payload


@app.get("/api/outcomes")
def api_outcomes(limit: int = 500):
    """Forward-outcome rows with net-return attribution (read-only ledger)."""
    return store.load_outcomes(limit=max(1, min(limit, 2000)))


@app.get("/api/calibration")
def api_calibration():
    """Prediction calibration scoreboard (serves the ledger read-only)."""
    return store.load_calibration()


@app.get("/api/tickets/{ticket_id}")
def api_ticket(ticket_id: str):
    """One mirrored ExecutionTicket payload (V2.4 read-only)."""
    payload = store.load_ticket(ticket_id)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"no ticket {ticket_id}")
    return payload


@app.get("/api/portfolio/snapshots/{snapshot_id}")
def api_portfolio_snapshot(snapshot_id: str):
    """One portfolio snapshot (constraints + resolver audit trail)."""
    payload = store.load_portfolio_snapshot(snapshot_id)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"no snapshot {snapshot_id}")
    return payload


@app.get("/api/positions")
def api_positions():
    """Open ledger positions (V2.4 read-only)."""
    return store.load_positions()


@app.get("/api/health")
def api_health():
    # sync def → Starlette threadpools it; the yfinance/DeepSeek probes block
    # for seconds and must not stall the event loop driving the analysis watcher.
    # The probes read os.environ: apply the operator's later .env edits first,
    # so the page judges the configuration the next run would be spawned with.
    runner.refresh_env_from_dotenv()
    return health.run_health()


@app.post("/api/analyze")
async def api_analyze(req: AnalyzeReq):
    raw = (req.ticker or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="ticker is required")
    # Validate the date inline (400, not _validate_date's 404) — this is a body
    # param submitted by the user, so a malformed value is a 400 bad-request,
    # not a missing resource. Round-trip pin (round-11): bare strptime accepts
    # non-zero-padded forms ("2026-9-1") that run_robust's own --date guard
    # rejects with exit 2 — a task accepted here would flip to error seconds
    # later in the subprocess. Accept exactly what the child accepts via the
    # SHARED canonical-ymd predicate (yialpha.cli.utils.is_canonical_ymd —
    # strftime round-trip, zero-padded ISO; the same function run_robust's
    # --date guard calls).
    if not is_canonical_ymd(req.date):
        raise HTTPException(status_code=400, detail=f"bad date: {req.date!r}")
    analysis_date = date.fromisoformat(req.date)
    if analysis_date > datetime.now().date():
        raise HTTPException(status_code=400, detail="analysis date cannot be in the future")
    if req.asset_type not in ("auto", "stock", "crypto", "crypto_spot", "crypto_perp"):
        raise HTTPException(status_code=400, detail=f"bad asset_type: {req.asset_type!r}")
    if req.language not in ("en", "zh"):
        raise HTTPException(status_code=400, detail=f"bad language: {req.language!r}")

    # Canonical symbol so the run is filed under the spelling the pipeline
    # stores (report_url resolves against the on-disk dir). Stock/crypto-
    # umbrella runs use the Yahoo convention (BTCUSD → BTC-USD); an explicit
    # Binance-venue run (crypto_perp/crypto_spot) keeps the CONTRACT symbol
    # (round-6: the Yahoo form used to win here too, so a web-submitted
    # BTCUSDT perp run was filed under "BTC-USD" while the run_robust CLI
    # files "BTCUSDT" — the same contract split into two ledger identities:
    # memory lessons, verify-history grouping, states-log dirs).
    if req.asset_type in ("crypto_spot", "crypto_perp"):
        from yialpha.dataflows.symbol_utils import normalize_symbol_for_venue

        try:
            ticker = normalize_symbol_for_venue(
                raw, "binance_spot" if req.asset_type == "crypto_spot" else "binance_perp"
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    else:
        ticker = normalize_ticker_symbol(raw)

    # Charset parity with the child (round-16): every batch frontend's
    # ``prepare_batch_run`` exits 2 on a ticker outside ``is_valid_ticker_input``
    # (letters/digits and ``._-^=``, <= 32 chars) — except this endpoint, which
    # let e.g. ``"BTC USDT"`` (the venue normalizer keeps the space) or
    # ``"BTC/USDT"`` / ``"BTC,USDT"`` (crypto-venue-shaped, so the market gate
    # below passes them) spawn a run that died seconds later. Same class as the
    # round-11 date pin: reject here, with the SHARED predicate, exactly what
    # the child rejects. Checked on the normalized symbol — the spelling that
    # goes into the child's argv, the on-disk dir and ``report_url``
    # (``#/t/<ticker>/<date>`` is not a valid SPA route with a ``/`` inside).
    if not is_valid_ticker_input(ticker):
        raise HTTPException(
            status_code=400,
            detail=f"bad ticker: {ticker!r} (letters/digits and ._-^=)",
        )

    # Market allowlist gate (US-listed equities + crypto only): reject right
    # here with a 400 + the shared policy message instead of letting the
    # run_robust subprocess die on it minutes into the run. This is the
    # raising twin of is_supported_market, so the wording stays
    # single-sourced across CLI/batch/web.
    from yialpha.dataflows.errors import UnsupportedMarketError
    from yialpha.dataflows.symbol_utils import require_supported_market

    try:
        require_supported_market(ticker)
    except UnsupportedMarketError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    # round-18: under ``auto`` a Binance contract symbol reaches the child
    # without --asset-type and detect_asset_type resolves it to the LEGACY
    # crypto track — a tokenized-stock perpetual then runs against Yahoo and
    # is judged DEGRADED after three full attempts, with no cancel. ``auto``
    # cannot pick between the two Binance venues: make the user.
    if req.asset_type == "auto" and _is_venue_contract_symbol(ticker):
        raise HTTPException(
            status_code=400,
            detail=(
                "auto cannot choose between the Binance perpetual and the Binance "
                f"spot track for {ticker} — pass crypto_perp or crypto_spot"
            ),
        )

    if runner.registry.is_busy():
        raise HTTPException(status_code=409, detail="an analysis is already running")
    # Re-probe the batch run locks on every submit (threadpool: the probe is
    # synchronous file-lock work and must not stall the watcher's event loop).
    orphans = await run_in_threadpool(runner.refresh_orphan_runs)
    # Nothing may await between the busy check and spawn()'s reservation of
    # the single slot (spawn reserves before its own first await), so the
    # check is repeated after the probe: a submit that finishes its probe
    # while another one launched a child must still answer 409.
    if runner.registry.is_busy():
        raise HTTPException(status_code=409, detail="an analysis is already running")
    # Only THIS run is refused — the one whose lock name is held. Another
    # ticker, or the same ticker on another date, runs next to it, as a
    # terminal run and a web run always could.
    stem = runner.run_lock_stem(ticker, req.date)
    if stem is not None and stem in orphans:
        raise HTTPException(
            status_code=409,
            detail=(
                f"an analysis of {ticker} for {req.date} is already running in "
                "another process — wait for it to finish"
            ),
        )
    try:
        task_id = await runner.spawn(ticker, req.date, req.asset_type, req.language)
    except Exception as exc:
        # The launch failed before any child existed; spawn() rolled its
        # reservation back, so the slot is free. The browser gets the reason
        # as JSON (round-18: it used to be a bare text/plain 500).
        raise HTTPException(status_code=500, detail=str(exc)) from None
    st = runner.registry.get(task_id)
    if st is None:
        # spawn() registered the task; this is unreachable in practice but
        # keeps the type contract honest (registry.get returns TaskState | None).
        raise HTTPException(status_code=500, detail="task registration failed")
    return {"task_id": task_id, "started_at": st.started_at}


@app.get("/api/tasks/{task_id}")
async def api_task(task_id: str):
    st = runner.registry.get(task_id)
    if st is None:
        # round-18: the tab of a run the previous server process started
        # polls an id this process never knew. Re-probe here (the only status
        # request whose answer depends on it): while that run is still in
        # flight the 404 says so instead of a bare "unknown task".
        orphans = await run_in_threadpool(runner.refresh_orphan_runs)
        detail = "unknown task"
        if orphans:
            detail = f"unknown task: {_orphan_note(orphans)}"
        raise HTTPException(status_code=404, detail=detail)
    now = st.finished_at if st.finished_at is not None else time.time()
    return {
        "status": st.status,
        "started_at": st.started_at,
        "elapsed_s": round(now - st.started_at, 1),
        "ticker": st.ticker,
        "date": st.date,
        "asset_type": st.asset_type,
        "attempt": st.attempt,
        "max_attempts": st.max_attempts,
        "report_dir": st.report_dir,
        # On success the rendered report lives at the analysis date's JSON,
        # which is exactly what run_robust just (re)wrote. Crypto venue
        # runs write the venue-suffixed file (…_<date>_perp|_spot) — carry
        # the suffix so the link resolves to the run just produced instead
        # of a 404 on the unsuffixed name that venue never writes.
        "report_url": (
            f"#/t/{st.ticker}/{st.date}"
            + (
                {"crypto_perp": "_perp", "crypto_spot": "_spot"}.get(
                    str(st.asset_type or ""), ""
                )
            )
            if st.status == "done"
            else None
        ),
        "log_tail": list(st.log_tail[-20:]),
        "error": st.error,
    }


if __name__ == "__main__":
    import uvicorn

    # Pass the app object (not the "web.app:app" string) so a re-import — which
    # would re-run the cwd assert and re-mount static under a different module
    # identity — never happens. reload stays off; the analysis subprocess is
    # the long-lived thing, not this server.
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
