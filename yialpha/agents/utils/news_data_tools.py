import re
from datetime import date
from typing import Annotated

from langchain_core.tools import tool

from yialpha.dataflows import quality
from yialpha.dataflows.interface import route_to_vendor
from yialpha.dataflows.utils import current_pit_end, get_analysis_date


def _pit_curr_date(curr_date):
    """Clamp an LLM-supplied curr_date to the run's pinned analysis date.

    Same guard as the sec_ownership tools: vendors
    PIT-filter (or refuse historical snapshots) by the passed ``curr_date``
    verbatim, so an LLM echoing a cached header's today-date must not
    disarm the gate. An EMPTY/omitted curr_date in a pinned (backtest) run
    falls back to the pinned date — "or empty for live mode" cannot be
    used to sidestep a historical gate (review P2-1); genuinely live runs
    have no pinned date and keep the empty value.
    """
    return current_pit_end(curr_date) or get_analysis_date() or curr_date


def _vendor_ticker(ticker: str) -> str:
    """Stock-vendor-ready ticker: a tokenized-stock perp's underlying.

    The LLM-facing tools receive the contract ticker ("MUUSDT") per the
    shared instrument-context contract, but these routes end at equity-only
    vendors (Yahoo / Alpha Vantage) that cannot answer the contract symbol.
    Resolve the Yahoo-ready underlying here — the same deterministic mapping
    the sentiment/news prefetch legs apply above the tool layer — so a tool
    call that follows the prompt still reaches real company data.
    Pure-crypto perps and plain equities resolve to None and pass through
    unchanged. Deferred import idiom as in sentiment_analyst (binance pulls
    a heavy module graph).
    """
    from yialpha.dataflows.binance import stock_perp_underlying

    return stock_perp_underlying(ticker) or ticker


#: A date bound the model may write in an unambiguous shape: a four-digit
#: year first, then month and day, separated by one of ``-`` / ``/`` / ``.``
#: (the same one twice), optionally followed by a time part. Year-first is
#: what makes it safe: ``13/11/2026`` cannot be read without guessing.
_DATE_SHAPE_RE = re.compile(r"^(\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?:[T ].*)?$", re.S)


def _iso_date_bound(value) -> str | None:
    """Reduce a date bound to its ``YYYY-MM-DD`` form, or ``None``.

    The graph entry normalizes ``propagate()``'s trade_date, but this tool
    still sees other forms by two paths: the LLM echoing the prompt's
    full-ISO header date ("2026-08-01 16:00:00"), and a programmatic direct
    call (the sentiment / news prefetch legs, tests). Both end at vendors
    that ``strptime`` the value verbatim — ``yfinance_news.get_news_yfinance``
    and Alpha Vantage's ``format_datetime_for_api`` — and news_data is a CORE
    category (fail-closed), so a ``ValueError`` there aborted the whole run.

    An unambiguous shape is normalised (``2026/08/01`` → ``2026-08-01``); a
    canonical date comes back byte-identical. Anything else is ``None`` and
    the caller answers the model with :func:`_invalid_bound` — we normalise
    the SHAPE, never invent a date, and no longer let a shape we do not
    recognise reach the vendor (2026-12-13: "2026/11/13" used to pass
    through, and with run_robust's LLM cache every retry replayed the same
    crashing call).
    """
    text = str(value).strip()
    m = _DATE_SHAPE_RE.match(text)
    if not m:
        return None
    year, _separator, month, day = m.groups()
    try:
        as_date = date(int(year), int(month), int(day))
    except ValueError:
        return None
    return as_date.isoformat()


def _invalid_bound(method: str, name: str, value) -> str:
    """Answer a date bound we cannot read, and put the miss on the ledger.

    The answer is what the model sees instead of a crash: it says which
    argument was wrong, what form is wanted, and that no lookup ran. The
    ledger gets a core miss under the tool's method name, so a model that
    corrects the call leaves it recovered and a model that never does leaves
    the run judged on what really happened — no news was fetched.
    """
    quality.record_sentinel(
        method, quality.KIND_CORE_ERROR,
        f"invalid {name}={value!r} (expected YYYY-MM-DD); the call never reached a vendor",
    )
    return (
        f"INVALID_ARGUMENT: {name} must be a date written as YYYY-MM-DD (got {value!r}); "
        "the news lookup was not run. Call the tool again with every date in that form. "
        "Do not guess a date, and do not report news you did not fetch."
    )


@tool
def get_news(
    ticker: Annotated[str, "Ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """
    Retrieve news data for a given ticker symbol.
    Uses the configured news_data vendor.
    Args:
        ticker (str): Ticker symbol
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format
    Returns:
        str: A formatted string containing news data
    """
    start, end = _iso_date_bound(start_date), _iso_date_bound(end_date)
    if start is None:
        return _invalid_bound("get_news", "start_date", start_date)
    if end is None:
        return _invalid_bound("get_news", "end_date", end_date)
    return route_to_vendor("get_news", _vendor_ticker(ticker), start, end)

@tool
def get_global_news(
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int | None, "Days to look back; omit to use the configured default"] = None,
    limit: Annotated[int | None, "Max articles to return; omit to use the configured default"] = None,
) -> str:
    """
    Retrieve global news data.
    Uses the configured news_data vendor. Defaults for look_back_days and
    limit come from DEFAULT_CONFIG (global_news_lookback_days,
    global_news_article_limit); pass explicit values to override.

    Args:
        curr_date (str): Current date in yyyy-mm-dd format
        look_back_days (int): Number of days to look back; omit to inherit config
        limit (int): Maximum number of articles to return; omit to inherit config

    Returns:
        str: A formatted string containing global news data
    """
    bound = _iso_date_bound(curr_date)
    if bound is None:
        return _invalid_bound("get_global_news", "curr_date", curr_date)
    return route_to_vendor("get_global_news", bound, look_back_days, limit)

@tool
def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol"],
    curr_date: Annotated[str | None, "current/as-of date in yyyy-mm-dd (the trade date, or empty for live mode)"] = None,
) -> str:
    """
    Retrieve insider transaction information about a company.
    Uses the configured news_data vendor. Dormant today (no analyst
    advertises it); the curr_date gate mirrors the vendor-side historical
    refusal so a future wiring cannot leak today's snapshot into a backtest.
    Args:
        ticker (str): Ticker symbol of the company
        curr_date (str | None): As-of date yyyy-mm-dd (empty for live mode)
    Returns:
        str: A report of insider transaction data
    """
    return route_to_vendor(
        "get_insider_transactions", _vendor_ticker(ticker),
        _pit_curr_date(curr_date),
    )
