"""Multi-ticker batch runner: analyze many tickers concurrently.

Concurrency is layered ABOVE ``propagate()`` — each ticker runs the exact same
graph the single-ticker path runs; nothing inside any agent changes. The iron
law (byte-equivalence to a serial run) holds because the concurrency layer adds
no new inputs, depth, or randomness to any ticker's analysis.

Why this is safe (see plan yialpha-prancy-acorn.md):
  * A pool of K long-lived YiAlphaGraph instances, one per worker, never shared
    across threads. Each instance is touched by exactly one thread, so the
    instance-mutation hazards (self.ticker at trading_graph.py:437, self.graph
    recompile at :448/:468, self.curr_state at :535, the memory_log object) are
    all single-writer and race-free.
  * Shared BACKING files (memory log, OHLCV cache) are serialized by their own
    file locks (yialpha.batch.locks) — installed unconditionally, harmless when
    uncontended.
  * One batch = one config. The submitting ContextVar snapshot is copied into
    every worker; a uniformity guard rejects an accidentally divergent graph
    config before any work begins.

Master switch ``batch_concurrency`` (default False): when off, the runner runs
strictly serial (K=1, deterministic order) and is byte-equivalent to today.
"""
from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path

from tqdm import tqdm

from yialpha.batch.locks import FileLock, RunLockTimeoutError, run_lock_timeout_s
from yialpha.dataflows.config import get_config, set_config, submit_with_context
from yialpha.dataflows.utils import safe_ticker_component
from yialpha.graph.trading_graph import YiAlphaGraph

logger = logging.getLogger(__name__)


class BatchInputError(ValueError):
    """Invalid batch request (bad tickers/date/workers/mixed asset classes).

    Every batch frontend (the Typer CLI command, ``scripts/run_batch.py``,
    any future web entry) maps this to exit code 2 with the message as-is —
    the single shared validation contract lives in :func:`prepare_batch_run`.
    """


def prepare_batch_run(
    tickers: list[str],
    date: str,
    asset_type: str = "auto",
    workers: int | None = None,
    results_dir: str | None = None,
) -> tuple[dict, str]:
    """Validate a batch request and assemble its runner config.

    Returns ``(config, resolved_asset_type)``. This is the ONE place the
    ``yialpha batch`` command and ``scripts/run_batch.py`` agree on: ticker
    charset, date format, one-class-per-batch, the explicit-``--workers``
    override semantics (``workers > 1`` forces the pool on, ``1`` forces
    serial, ``None`` honors the env/default), and the optional results_dir
    override. Presentation (console table vs plain prints) stays per
    frontend; behavior and exit codes are byte-identical between them.

    Raises :class:`BatchInputError` with a user-facing message.
    """
    from yialpha.cli.utils import (
        FUTURE_DATE_POLICY,
        detect_asset_type,
        is_canonical_ymd,
        is_future_analysis_date,
        is_valid_ticker_input,
    )
    from yialpha.dataflows.errors import UnsupportedMarketError
    from yialpha.dataflows.symbol_utils import require_supported_market
    from yialpha.default_config import DEFAULT_CONFIG

    if not tickers:
        # Both frontends require >=1 ticker (argparse nargs="+" / typer),
        # but a programmatic caller must hit the exit-2 contract, not a
        # bare IndexError from the detect_asset_type(tickers[0]) below.
        raise BatchInputError("No tickers given")
    bad = [t for t in tickers if not is_valid_ticker_input(t)]
    if bad:
        raise BatchInputError(f"Invalid ticker(s): {bad} (letters/digits and ._-^=)")
    # Market allowlist gate (US-listed equities + crypto only). Every batch
    # frontend — the Typer command, scripts/run_batch.py, run_robust and the
    # web-spawned subprocess — routes through prepare_batch_run, so one check
    # enforces the policy for all of them. The gate's message already names
    # the ticker and states the policy; re-raising it as BatchInputError
    # keeps the exit-2 validation contract for every frontend.
    for t in tickers:
        try:
            require_supported_market(t)
        except UnsupportedMarketError as exc:
            raise BatchInputError(str(exc)) from None
    # Round-13: bare strptime accepted non-zero-padded forms ("2026-9-1") —
    # the batch ran to completion, but its full_states_log_<date>.json then
    # never matches the web store's canonical _DATE_RE, so the run silently
    # vanished from web history. Reuse the round-11 shared predicate so batch
    # rejects exactly the set run_robust and the web endpoint reject (same
    # BatchInputError -> exit-2 contract as every other input check here).
    if not is_canonical_ymd(date):
        raise BatchInputError(f"Bad date (need YYYY-MM-DD): {date}")
    # Round-18: a date after today is refused before any graph is built. The
    # web endpoint answers "analysis date cannot be in the future" on the same
    # local-calendar clock (web/app.py, ``api_analyze``); a batch used to pay
    # for the analysts first and lose every price call to the staleness guard.
    if is_future_analysis_date(date):
        raise BatchInputError(f"{date}: {FUTURE_DATE_POLICY}")

    resolved = asset_type
    if resolved == "auto":
        resolved = detect_asset_type(tickers[0]).value
        mismatch = [t for t in tickers if detect_asset_type(t).value != resolved]
        if mismatch:
            raise BatchInputError(
                f"Mixed asset classes in one batch: {tickers[0]} is {resolved}, "
                f"but {mismatch} differ. Use one class per batch."
            )

    config = DEFAULT_CONFIG.copy()
    if workers is not None:
        if workers < 1:
            raise BatchInputError("workers must be at least 1")
        config["batch_concurrency"] = workers > 1
    if results_dir:
        config["results_dir"] = results_dir
    return config, resolved


def batch_selected_analysts(
    asset_type: str,
    tickers: list[str],
    base: tuple = ("market", "social", "news", "fundamentals"),
) -> tuple:
    """Interactive-CLI analyst parity for batch frontends.

    The interactive path drops the Fundamentals Analyst for crypto runs (a
    pure crypto has no company fundamentals) while keeping it for
    tokenized-stock perps (they read the UNDERLYING US equity). Batch graphs
    share one analyst tuple across the worker pool, so the per-ticker rule
    collapses to a union: drop Fundamentals when the batch is crypto-family
    AND no ticker resolves to a tokenized-stock perp; stock batches and
    mixed perp batches return ``base`` unchanged (a mixed batch stays
    over-inclusive — the fundamentals analyst degrades to an honest
    no-data section for the pure-crypto tickers, exactly as before this
    helper existed).
    """
    from yialpha.cli.models import AnalystType, AssetType
    from yialpha.cli.utils import filter_analysts_for_asset_type

    try:
        at = AssetType(asset_type)
    except ValueError:
        return tuple(base)
    try:
        analysts = [AnalystType(a) for a in base]
    except ValueError:
        return tuple(base)
    if at == AssetType.CRYPTO_PERP:
        # Same ordering contract as the interactive CLI: warm the live
        # EQUITY-perp listing BEFORE the filter so tokenized-stock perps
        # are recognized (fetch failure degrades to the static seed, logged
        # by the vendor).
        from yialpha.dataflows.binance import warm_equity_perp_bases

        warm_equity_perp_bases()
    per_ticker = {
        tuple(filter_analysts_for_asset_type(analysts, at, t)) for t in tickers
    }
    union = [a for a in base if any(AnalystType(a) in kept for kept in per_ticker)]
    # V2.3 positioning split: filter_analysts_for_asset_type APPENDS the
    # never-user-selected Positioning Analyst for flag-on crypto_perp runs,
    # but `union` above intersects against the four-key `base` universe, so
    # the appended analyst would be silently dropped here (end-to-end dead
    # switch). Merge any per-ticker extras (in practice only POSITIONING)
    # back in, deterministically appended at the tail in a stable order —
    # the execution-plan builder re-pins the run position right after
    # "market", so the tail order here carries no semantics. Flag-off /
    # stock runs keep extras empty and return exactly the pre-V2.3 union.
    extras = sorted({a.value for kept in per_ticker for a in kept} - set(base))
    return tuple(union) + tuple(extras)


@contextmanager
def serialized_run(
    config: dict, ticker: str, trade_date: str, asset_type: str
) -> Iterator[None]:
    """Serialize one logical run across threads *and* processes.

    A run touches both checkpoint/cache state and final report/temp paths. Lock
    under both configured roots so independently launched CLI/Web processes
    coordinate whenever either shared resource would collide. User-controlled
    values are validated or hashed before becoming path components.
    """
    safe_ticker = safe_ticker_component(ticker.strip().upper())
    # Reports, checkpoints and temporary state are currently keyed only by
    # ticker/date. Keep asset_type in this public API for caller compatibility,
    # but deliberately leave it out of the lock key: unlike asset modes must
    # still serialize instead of racing on those shared paths.
    del asset_type
    run_digest = hashlib.sha256(
        json.dumps(
            [safe_ticker, str(trade_date)],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:24]

    lock_paths: set[Path] = set()
    for config_key in ("data_cache_dir", "results_dir"):
        root_value = config.get(config_key)
        if not root_value:
            raise ValueError(f"{config_key} is required for batch run locking")
        lock_dir = Path(root_value).expanduser().resolve() / ".run_locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_paths.add(lock_dir / f"{safe_ticker}-{run_digest}")

    with ExitStack() as stack:
        # Stable acquisition order prevents deadlock when the two configured
        # roots differ between otherwise overlapping callers.
        # Round-18: the wait is no longer silent — the lock is labelled with
        # what it guards, so a long wait is reported with the ticker/date and
        # the holder — and can be bounded by YIALPHA_RUN_LOCK_TIMEOUT_S (per
        # lock; default 0 = wait as long as before).
        timeout_s = run_lock_timeout_s()
        for path in sorted(lock_paths, key=str):
            stack.enter_context(
                FileLock(path, label=f"{safe_ticker} {trade_date}", timeout_s=timeout_s)
            )
        yield


# Config keys that drive LLM + vendor behaviour. Workers intentionally share
# one submitting context snapshot, so divergent graph configs are rejected;
# results/cache roots are shared and intentionally excluded from this check.
_UNIFORM_CONFIG_KEYS = (
    "llm_provider",
    "deep_think_llm",
    "quick_think_llm",
    "backend_url",
    "data_vendors",
    "tool_vendors",
    "benchmark_ticker",
)


def _config_signature(config: dict) -> str:
    """Stable hash of the config keys that must be uniform across workers."""
    payload = {k: config.get(k) for k in _UNIFORM_CONFIG_KEYS}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


class _TickerLogFilter(logging.Filter):
    """Tag log records with the ticker of the worker thread emitting them.

    Lets interleaved stderr stay attributable under concurrency. Reads a
    threading.local so each worker thread tags only its own records; records
    from the main thread (no ticker set) pass through unmodified. Idempotent.
    """

    def __init__(self, ctx: threading.local):
        super().__init__()
        self._ctx = ctx

    def filter(self, record: logging.LogRecord) -> bool:
        ticker = getattr(self._ctx, "ticker", None)
        if ticker and not getattr(record, "_batch_tagged", False):
            record._batch_tagged = True  # type: ignore[attr-defined]
            record.msg = f"[{ticker}] {record.getMessage()}"
            record.args = ()  # msg already formatted; don't re-interpolate
        return True


def _clean_ticker(ticker: str) -> str:
    """The spelling propagate() and the report / state-log directories use.

    The market gate's cleaning — strip, upper-case, trailing ``+`` dropped.
    The web API and the interactive prompt already hand BatchRunner this
    spelling; run_batch.py and run_robust's child handed over the raw one,
    so ``--tickers aapl`` and a web run of ``AAPL`` filed two identities
    (separate directories on a case-sensitive filesystem, separate rows in
    the accuracy report). A ticker the gate refuses comes back stripped only:
    its failure stays where it was.
    """
    stripped = ticker.strip()
    try:
        from yialpha.dataflows.errors import UnsupportedMarketError
        from yialpha.dataflows.symbol_utils import require_supported_market

        return require_supported_market(stripped)
    except UnsupportedMarketError:
        return stripped


class BatchRunner:
    """Run propagate() for many tickers across a pool of K worker graphs.

    Parameters
    ----------
    config : dict
        Base config (DEFAULT_CONFIG + env overrides). One asset class only.
    workers : int, optional
        Pool size K. Defaults to ``config["batch_workers"]``. Ignored (forced to
        1) when ``config["batch_concurrency"]`` is False.
    selected_analysts : tuple, optional
        Passed through to every YiAlphaGraph (default: all four analysts).
    graph_factory : callable, optional
        Override graph construction (testing). Must build graphs sharing the
        passed config's uniform keys.
    progress : bool, optional
        Show a tqdm progress bar (default True). Set False under a Rich UI.
    """

    def __init__(
        self,
        config: dict,
        *,
        workers: int | None = None,
        selected_analysts: tuple = ("market", "social", "news", "fundamentals"),
        graph_factory: Callable[[dict], YiAlphaGraph] | None = None,
        progress: bool = True,
    ):
        self.config = config
        self.progress = progress
        self.selected_analysts = selected_analysts
        self._graph_factory = graph_factory or self._default_graph_factory
        self._signature = _config_signature(config)

        # Graph construction and every worker submission below inherit this
        # exact context snapshot. ContextVar values do not otherwise cross a
        # ThreadPoolExecutor boundary.
        set_config(config)
        self._runtime_config = get_config()

        concurrency = bool(config.get("batch_concurrency", False))
        requested = workers if workers is not None else int(config.get("batch_workers", 3))
        # Master switch off → strictly serial (K=1), byte-equivalent to today.
        self.workers = max(1, requested) if concurrency else 1

        # Per-thread ticker context for log attribution. The filter must sit
        # on the root logger's HANDLERS, not on the root logger itself: a
        # logger-level filter only sees records emitted directly on that
        # logger, so records from ``yialpha.*`` child loggers (where all of
        # our modules log) propagate straight past it — the tagging never
        # fired. Handler-level filters run for every record the handler
        # processes, propagated ones included. Requires setup_logging() to
        # have run first (every entry point does, at import); a handler added
        # later is picked up by the next BatchRunner construction.
        self._worker_ctx = threading.local()
        self._log_filter: _TickerLogFilter | None = _TickerLogFilter(self._worker_ctx)
        for handler in logging.getLogger().handlers:
            handler.addFilter(self._log_filter)

        # Build the K-graph pool up front. set_config() is idempotent for
        # identical configs, so the last construction leaves the global in the
        # right state for every worker.
        self._pool: queue.Queue = queue.Queue()
        for _ in range(self.workers):
            graph = self._graph_factory(config)
            self._assert_uniform(graph.config)
            self._pool.put(graph)

    # -- public API ---------------------------------------------------------

    def run(
        self,
        tickers: list[str],
        trade_date: str,
        asset_type: str = "stock",
    ) -> list[dict]:
        """Analyze every ticker for ``trade_date``; one result dict per ticker.

        Single-ticker failures are recorded (``error`` key), not raised, so one
        bad symbol doesn't abort the batch — unless ``batch_fail_fast`` is set.
        Results are returned in the input ticker order.
        """
        # Round-17 follow-up: the batch entry points validate the STRIPPED
        # ticker but handed the original string down, so ``--tickers " AAPL "``
        # reached propagate() with its spaces and only failed when a report
        # directory was named after it. Every entry point (the Typer command,
        # run_batch.py, run_robust's child) hands its tickers over here.
        tickers = self._dedup([_clean_ticker(t) for t in tickers])

        if self.workers == 1:
            return self._run_serial(tickers, trade_date, asset_type)
        return self._run_concurrent(tickers, trade_date, asset_type)

    def close(self) -> None:
        """Remove the log filter from every root handler (idempotent).

        Safe to skip at process exit. Removal scans all current root handlers
        (not just the ones seen at construction) so a ``setup_logging`` handler
        swap between construction and close cannot leak the filter.
        """
        flt = getattr(self, "_log_filter", None)
        if flt is not None:
            for handler in logging.getLogger().handlers:
                handler.removeFilter(flt)
            self._log_filter = None

    def __enter__(self) -> BatchRunner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- internals ----------------------------------------------------------

    def _default_graph_factory(self, config: dict) -> YiAlphaGraph:
        return YiAlphaGraph(self.selected_analysts, debug=False, config=config)

    def _assert_uniform(self, graph_config: dict) -> None:
        if _config_signature(graph_config) != self._signature:
            raise ValueError(
                "All batch workers must share an identical config for the "
                "LLM/vendor keys. YiAlphaGraph.__init__ mutates a module-global "
                "via set_config(), so divergent configs would clobber each other "
                "(one worker fetching another asset class's data vendors)."
            )

    def _dedup(self, tickers: list[str]) -> list[str]:
        if not self.config.get("batch_dedup_tickers", True):
            return list(tickers)
        seen, unique = set(), []
        for t in tickers:
            key = t.strip().upper()
            if key not in seen:
                seen.add(key)
                unique.append(t)
        if len(unique) != len(tickers):
            logger.warning(
                "Removed %d duplicate ticker(s) from the batch "
                "(same-ticker concurrency would race the OHLCV cache/checkpoint DB).",
                len(tickers) - len(unique),
            )
        return unique

    def _run_one(self, ticker: str, trade_date: str, asset_type: str) -> dict:
        """Acquire a graph from the pool, run propagate + save_reports, release."""
        # Defensive re-bind: normal submissions already carry a copied context,
        # but this also covers a runner constructed in one context and invoked
        # from another. Nested fan-out submissions then inherit the same config.
        set_config(self._runtime_config)
        queued = time.monotonic()
        try:
            with serialized_run(self._runtime_config, ticker, trade_date, asset_type):
                self._worker_ctx.ticker = ticker
                graph = self._pool.get()
                start = time.monotonic()
                try:
                    final_state, signal = graph.propagate(
                        ticker, trade_date, asset_type=asset_type
                    )
                    report_path = graph.save_reports(final_state, ticker)
                    return {
                        "ticker": ticker,
                        "state": final_state,
                        "signal": signal,
                        "report_path": report_path,
                        "elapsed": time.monotonic() - start,
                        "error": None,
                    }
                except Exception as exc:
                    # One ticker failing must not abort the batch.
                    logger.exception("Ticker %s failed in batch", ticker)
                    return {
                        "ticker": ticker,
                        "state": None,
                        "signal": None,
                        "report_path": None,
                        "elapsed": time.monotonic() - start,
                        "error": exc,
                    }
                finally:
                    self._pool.put(graph)
                    self._worker_ctx.ticker = None
        except RunLockTimeoutError as exc:
            # Round-18: the run lock was never obtained (YIALPHA_RUN_LOCK_TIMEOUT_S),
            # so no graph was taken from the pool and nothing ran. Recorded like
            # any other per-ticker failure — the batch goes on, and the serial
            # path no longer crashes on it.
            logger.error("Ticker %s: %s", ticker, exc)
            return {
                "ticker": ticker,
                "state": None,
                "signal": None,
                "report_path": None,
                "elapsed": time.monotonic() - queued,
                "error": exc,
            }

    def _run_serial(
        self, tickers: list[str], trade_date: str, asset_type: str
    ) -> list[dict]:
        iterable = (
            tqdm(tickers, desc="batch", unit="ticker") if self.progress else tickers
        )
        return [self._run_one(t, trade_date, asset_type) for t in iterable]

    def _run_concurrent(
        self, tickers: list[str], trade_date: str, asset_type: str
    ) -> list[dict]:
        fail_fast = bool(self.config.get("batch_fail_fast", False))
        results_by_future: dict = {}
        failed_ticker: str | None = None
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            future_to_ticker = {
                submit_with_context(ex, self._run_one, t, trade_date, asset_type): t
                for t in tickers
            }
            pbar = (
                tqdm(total=len(tickers), desc="batch", unit="ticker")
                if self.progress
                else None
            )
            try:
                for fut in as_completed(future_to_ticker):
                    t = future_to_ticker[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:
                        # _run_one already catches per-ticker errors; this guards
                        # the pool itself (e.g. BrokenThreadPool).
                        res = {
                            "ticker": t,
                            "state": None,
                            "signal": None,
                            "report_path": None,
                            "elapsed": 0.0,
                            "error": exc,
                        }
                    results_by_future[fut] = res
                    if pbar:
                        pbar.update(1)
                    if fail_fast and res["error"] is not None:
                        failed_ticker = t
                        for f in future_to_ticker:
                            if f is not fut:
                                f.cancel()
                        break
            finally:
                if pbar:
                    pbar.close()

        # Leaving the executor waits for already-running work and cancels only
        # futures that had not started. Record every input position explicitly:
        # the old ticker-keyed reconstruction raised KeyError as soon as
        # fail-fast left a future uncollected (and also collapsed duplicates).
        for fut, ticker in future_to_ticker.items():
            if fut in results_by_future:
                continue
            if fut.cancelled():
                error = RuntimeError(
                    f"cancelled by batch_fail_fast after {failed_ticker or 'another ticker'} failed"
                )
                results_by_future[fut] = {
                    "ticker": ticker,
                    "state": None,
                    "signal": None,
                    "report_path": None,
                    "elapsed": 0.0,
                    "error": error,
                }
                continue
            try:
                results_by_future[fut] = fut.result()
            except Exception as exc:
                results_by_future[fut] = {
                    "ticker": ticker,
                    "state": None,
                    "signal": None,
                    "report_path": None,
                    "elapsed": 0.0,
                    "error": exc,
                }

        return [results_by_future[fut] for fut in future_to_ticker]
