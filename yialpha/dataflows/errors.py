"""Vendor data-error taxonomy.

A single hierarchy so the routing layer reacts by *behavior*, not by vendor:
every condition where a vendor cannot return usable data derives from
``VendorError``, and the router catches the base types. A new vendor raises
these (or a thin vendor-named subclass) and needs no new ``except`` clause.

    VendorError
    ├── NoMarketDataError          no usable rows (empty result OR stale data)
    │   └── SourceWindowUnavailableError   the vendor's feed cannot reach the
    │                                      window (a latest-N feed, a past date)
    ├── VendorRateLimitError       transient throttle -> skip to next vendor
    ├── VendorTransportError       could not reach the vendor, retries spent
    │                              -> the chain's error, with its cause intact
    └── VendorNotConfiguredError   missing API key/config -> vendor unavailable

The number of types is the number of distinct router reactions, not the number
of human-describable causes: empty and stale data get identical handling, so
they share ``NoMarketDataError`` and differ only in the free-text ``detail``.
"""

from __future__ import annotations


class VendorError(Exception):
    """Base for any condition where a vendor could not return usable data."""


class NoMarketDataError(VendorError):
    """A vendor returned no usable rows for a symbol (empty result or stale data).

    Carries both the symbol the user requested and the canonical symbol the
    vendor was actually queried with, plus a free-text ``detail``, so callers
    can build a clear message instead of emitting a vendor-specific empty
    string into the data channel.
    """

    def __init__(self, symbol: str, canonical: str | None = None, detail: str = ""):
        self.symbol = symbol
        self.canonical = canonical or symbol
        self.detail = detail
        # Vendor error-body code (e.g. Binance's in-200 {"code": -4104, ...}),
        # set by fetchers that parse one. Lets callers tell an API-level
        # rejection apart from a transport failure without parsing text.
        self.vendor_code: int | str | None = None
        msg = f"No market data for {symbol!r}"
        if canonical and canonical != symbol:
            msg += f" (queried as {canonical!r})"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class SourceWindowUnavailableError(NoMarketDataError):
    """A vendor is up, but its feed cannot cover the requested window.

    Yahoo's per-ticker news and its Search both return only the ``N`` most
    recent stories, and the window filter runs on this side. For an analysis
    date further back than those stories reach the vendor answers and has
    nothing to return — on 2026-12-13 both feeds reached one to two days
    back. Nothing is broken and no retry can help, so the router records it
    as a source limit rather than a core miss: ``run_robust.py`` used to
    re-run a finished analysis three times over a window the source never
    had (a Monday-morning run dated Friday, every week).

    Still a :class:`NoMarketDataError`: the vendor chain moves on to the
    next vendor exactly as for any other no-data answer.
    """


class VendorTransportError(VendorError):
    """The vendor could not be reached, and the transport retries ran out.

    Not a :class:`NoMarketDataError`: nothing says the symbol has no data —
    the request never completed. Raised where a vendor retries transport
    failures itself (Binance's ``binance_http_retries``); before it existed
    the exhausted call was reported as "no market data for <symbol>", and
    the router told the analyst the symbol "may be invalid, delisted, not
    covered" while dropping the actual cause (``Read timed out …``) from the
    ledger. The router keeps it as the chain's first error: an optional
    category answers ``DATA_UNAVAILABLE`` with the message, a core one
    records ``core_error`` and raises it.
    """


class VendorRateLimitError(VendorError):
    """A vendor throttled the request; the router skips to the next vendor."""


class VendorNotConfiguredError(VendorError, ValueError):
    """A vendor was selected but its API key/configuration is missing.

    Also a ``ValueError`` so existing callers that catch ``ValueError`` keep
    working while the routing layer can treat it as "vendor unavailable".
    """


class UnsupportedMarketError(ValueError):
    """Input rejected by the market allowlist gate (non-US / non-crypto symbol).

    Not a :class:`VendorError`: nothing failed at a vendor — the request was
    refused before any fetch because the project only supports US-listed
    equities/ETFs and crypto (A-shares, HK/other exchanges, spot forex and
    commodity/index CFDs were removed). Raised by
    :func:`yialpha.dataflows.symbol_utils.require_supported_market`; the
    offending symbol is on the ``ticker`` attribute and the message states
    the policy so entry points (CLI prompt, batch validation, web 400) can
    surface it verbatim. A ``ValueError`` so generic input-validation
    handlers catch it alongside other bad-input errors.
    """

    def __init__(self, ticker: str, reason: str = ""):
        self.ticker = ticker
        self.reason = reason
        msg = f"Unsupported market for {ticker!r}"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)
