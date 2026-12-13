"""Shared on-disk caching / throttling helpers for data vendors.

Before this module existed, the same TTL-cache-read/fetch/stale-fallback loop
was copy-pasted per vendor (sec_edgar, fred, and the since-removed A-share
vendors) plus a fourth
variant in ``backtest/factor_model.py`` — four implementations of one contract
that had already drifted (different warning formats, one bypassing the config
layer to read ``YIALPHA_CACHE_DIR`` directly). This module is the single
implementation of that contract:

* **fresh** cache (mtime within ``ttl_days``) is served without a network call;
* on a miss the caller's ``fetch`` runs and the result is written best-effort;
* on a fetch failure a **stale** cache is served with a WARNING that includes
  the cache age, but only up to ``YIALPHA_DATA_CACHE_MAX_STALE_DAYS`` (default
  30) — beyond the cap the failure re-raises instead (an arbitrarily old cache
  is worse than an honest error). Every stale serve also records a
  ``stale_cache`` data-quality sentinel, because the call "succeeds" and the
  router would otherwise never see the degradation;
* if no cache exists either, the failure either re-raises (fail-closed, the
  vendor turns it into its typed error) or returns ``None`` (``fail_open=True``,
  for advisory data whose absence must not abort a run).

Also hosts :class:`MinIntervalThrottle`, the thread-safe minimum spacing that
vendors previously implemented privately, and :func:`vendor_cache_dir`,
the single resolver for ``<data_cache_dir>/<vendor>/`` (config-aware, with the
``~/.yialpha/cache`` fallback in exactly one place).

Security: every cache filename passes :func:`sanitize_cache_filename` (an
allowlist — only ``[A-Za-z0-9._-()]`` characters, and never ``.``/``..``), and the
joined path is re-checked with ``os.path.commonpath`` against the normalized
``base_dir``. A ticker-derived filename containing ``..`` or a path separator
can therefore never resolve outside the cache directory.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import quality
from .config import get_config
from .utils import replace_retry_on_windows

logger = logging.getLogger(__name__)

#: Fallback cache root when the config carries no ``data_cache_dir``. Kept in
#: one place; every vendor cache resolves through :func:`cache_base_dir`.
_DEFAULT_CACHE_BASE = os.path.join(os.path.expanduser("~"), ".yialpha", "cache")

#: A cache filename must be one plain component of these characters only.
#: Anything containing a separator, ``..``, a drive letter, or shell/percent
#: metacharacters is rejected before it is ever joined onto the cache dir.
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._\-()]+$")


def cache_base_dir() -> str:
    """Resolve the shared on-disk cache root (config-aware)."""
    cfg = get_config()
    return cfg.get("data_cache_dir") or _DEFAULT_CACHE_BASE


def vendor_cache_dir(name: str) -> str:
    """Return ``<cache-root>/<name>``, creating it if missing."""
    path = os.path.join(cache_base_dir(), name)
    os.makedirs(path, exist_ok=True)
    return path


def sanitize_cache_filename(filename: str) -> str:
    """Validate a cache filename against a strict allowlist and return it.

    Cache filenames embed ticker-derived strings (e.g. ``daily_BTC-USD.json``).
    This allowlist (mirrors ``safe_ticker_component``'s contract) guarantees
    the value is a single plain path component: no separators, no ``..``, no
    absolute/drive forms. Raises ``ValueError`` on anything else.
    """
    if (
        not filename
        or filename in (".", "..")
        or not _SAFE_FILENAME_RE.fullmatch(filename)
    ):
        raise ValueError(
            f"unsafe cache filename {filename!r}: must match "
            f"{_SAFE_FILENAME_RE.pattern} (single path component)"
        )
    return filename


def cache_file_path(base_dir: str, filename: str) -> Path:
    """Build the on-disk cache path from sanitized parts.

    The filename is allowlist-validated (:func:`sanitize_cache_filename`) and
    the joined result is containment-checked against the normalized
    ``base_dir`` (symlinks resolved), so the returned path provably stays
    inside the cache directory.
    """
    clean = sanitize_cache_filename(filename)
    real_path = os.path.realpath(os.path.join(base_dir, clean))
    real_base = os.path.realpath(base_dir)
    try:
        common = os.path.commonpath([real_path, real_base])
    except ValueError:  # different drives (Windows) — definitely an escape
        common = ""
    if common != real_base:
        raise ValueError(
            f"cache path {filename!r} resolves outside the cache directory "
            f"{real_base!r}"
        )
    return Path(base_dir) / clean


#: Complement of the allowlist above, for normalizing (not validating).
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-()]")


def safe_cache_component(value: str) -> str:
    """Flatten any string into a single safe cache-filename component.

    Unlike :func:`sanitize_cache_filename`, which *validates* and raises,
    this *normalizes*: every character outside the allowlist becomes ``_``.
    Use it for filename parts derived from external identifiers — e.g. EDGAR
    ``primaryDocument`` values carry rendering prefixes with a path separator
    (``xslF345X05/wk-form4_20250130.xml``) — so the cache key can never fail
    the data call or silently split into a bogus subdirectory.
    """
    return _UNSAFE_FILENAME_RE.sub("_", value)


class MinIntervalThrottle:
    """Thread-safe minimum spacing between consecutive calls.

    Each vendor holds one instance; :meth:`wait` blocks (holding the instance
    lock, so callers queue up) until ``min_interval`` has elapsed since the
    last released call. Uses a monotonic clock, so wall-clock adjustments
    (NTP steps, DST) cannot create negative or huge sleeps.
    """

    def __init__(self, min_interval: float) -> None:
        self._min_interval = float(min_interval)
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            elapsed = time.monotonic() - self._last
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last = time.monotonic()


def _mtime_age_days(path: Path) -> float:
    try:
        return (time.time() - path.stat().st_mtime) / 86_400.0
    except OSError:
        return float("inf")


def max_stale_days() -> float:
    """Configured cap (days) beyond which a stale cache is refused on failure.

    ``YIALPHA_DATA_CACHE_MAX_STALE_DAYS`` (default 30). ``0`` is valid and
    means "never serve stale" (fully fail-closed); negative/garbage/non-finite
    values fall back to the default rather than silently disabling the cap
    (an infinite cap would serve a cache of any age).
    """
    try:
        n = float(get_config().get("data_cache_max_stale_days", 30))
    except (TypeError, ValueError):
        return 30.0
    return n if n >= 0 and math.isfinite(n) else 30.0


def _format_age(age_days: float) -> str:
    """An age in the unit a reader can use.

    Every cache with a minute-scale TTL (news search, the social feeds) used
    to read "age 0.0 days" for its first 2.4 hours — a 45-minute-old reply
    served as stale looked brand new (2026-12-13).
    """
    if not math.isfinite(age_days):
        return "unknown age"
    if age_days < 1 / 24:
        return f"{age_days * 1_440:.1f} minutes"
    if age_days < 1:
        return f"{age_days * 24:.1f} hours"
    return f"{age_days:.1f} days"


def _age_seconds(mtime: float) -> float:
    """Age of a cache file in seconds, clamped at zero.

    On NTFS the stored mtime (100ns units, rounded up by the write path) can
    sit a fraction of a millisecond AHEAD of the immediately following
    ``time.time()`` reading, yielding a negative age. With the raw difference
    a ``ttl_days=0`` caller ("always refetch") would see ``negative < 0`` and
    wrongly serve the just-written bytes as fresh — the exact flake pinned by
    ``test_disk_cache_persistent_denial_still_best_effort`` on Windows. A
    negative age is indistinguishable from zero for every decision this
    module makes, so clamp it.
    """
    return max(0.0, time.time() - mtime)


def cached_or_fetch(
    base_dir: str,
    filename: str,
    fetch: Callable[[], bytes],
    *,
    ttl_days: float | Callable[[bytes | None], float],
    vendor: str,
    fail_open: bool = False,
    stale_cap_days: float | None = None,
) -> bytes | None:
    """Serve ``base_dir/filename`` from a fresh cache, else fetch and cache.

    The on-disk path is built exclusively inside this function via
    :func:`cache_file_path` (allowlisted single-component filename,
    containment-checked against the normalized ``base_dir``) — callers never
    hand in a raw filesystem path.

    Failure policy (identical for every vendor — see module docstring):

    * fetch fails + a stale cache exists -> WARNING (with age) + serve stale;
    * fetch fails + no cache -> re-raise, or return ``None`` when
      ``fail_open=True`` (advisory data only);
    * the cache write after a successful fetch is best-effort (an unwritable
      cache directory must never fail a data call that already succeeded).

    ``ttl_days`` may be fractional (e.g. ``1/24`` for one hour). It may also
    be a CALLABLE over the cached bytes (``bytes | None``, evaluated once per
    call after the cache read and before the freshness check) returning the
    effective TTL — content-aware TTL: a vendor whose payload proves the
    series is already final (e.g. the analysis date's daily bar is present,
    and daily bars are published post-close only) can extend the
    TTL based on what is cached instead of a blind wall-clock age. A plain
    float behaves exactly as before (byte-compatible for every existing
    caller).
    ``stale_cap_days`` optionally tightens the stale-serve ceiling for THIS
    caller below the global ``data_cache_max_stale_days`` — minute-scale
    data (social feeds) must not be served days old even though the global
    cap allows it; the tighter of the two caps wins.
    """
    # Sanitized + containment-checked inside cache_file_path; the validated
    # Path is the only object ever opened for this cache entry.
    validated = cache_file_path(base_dir, filename)

    stale: bytes | None = None
    stale_mtime: float | None = None
    try:
        stale = validated.read_bytes()
        # Capture the mtime while the bytes are in hand: a separate stat after
        # the read races with deletion (TOCTOU) and would discard fresh bytes
        # we already hold.
        stale_mtime = validated.stat().st_mtime
    except OSError:
        stale = None

    ttl = ttl_days(stale) if callable(ttl_days) else ttl_days
    if stale is not None and stale_mtime is not None and _age_seconds(
        stale_mtime
    ) < ttl * 86_400.0:
        return stale

    try:
        raw = fetch()
    except Exception:
        if stale is not None:
            # Age is computed from the captured mtime when possible; a file
            # that vanished since the read counts as infinitely old.
            age = (
                _age_seconds(stale_mtime) / 86_400.0
                if stale_mtime is not None
                else _mtime_age_days(validated)
            )
            global_cap = max_stale_days()
            cap = (
                min(global_cap, stale_cap_days)
                if stale_cap_days is not None
                else global_cap
            )
            if age > cap:
                # Fail-closed: an arbitrarily old cache is worse than an
                # honest error — the vendor layer turns this into its typed
                # error and the router records a sentinel.
                logger.warning(
                    "%s: fetch failed and cache %s is %.1f days old (over the "
                    "%.4f-day cap); refusing to serve stale data",
                    vendor, validated, age, cap,
                )
                if fail_open:
                    return None
                raise
            logger.warning(
                "%s: fetch failed; serving STALE cache for %s (age %s)",
                vendor, validated, _format_age(age),
            )
            # The serve "succeeds", so the router would never see the failure
            # — record it as data-quality evidence instead so the run's
            # report/DEGRADED verdict can reflect it.
            quality.record_sentinel(
                f"{vendor}/{filename}",
                quality.KIND_STALE_CACHE,
                f"served stale cache (age {_format_age(age)}) after fetch failure",
            )
            return stale
        if fail_open:
            logger.warning(
                "%s: fetch failed for %s and no cache exists", vendor, validated
            )
            return None
        raise

    # Atomic publish: write a same-directory temp file FIRST, then os.replace
    # it over the target. A plain ``write_bytes`` truncates the existing cache
    # at open time, so a crash (or a concurrent reader) between open and last
    # write leaves a TRUNCATED file whose fresh mtime then serves as "fresh"
    # for the whole TTL — a poisoned cache no fetch ever repairs. os.replace is
    # atomic on both POSIX and Windows, so readers observe either the complete
    # old file or the complete new one, never a partial write. The temp name is
    # process/thread-unique so two writers of the same entry cannot interleave
    # into one temp file; flush() (not fsync) suffices — it protects against
    # process death, which is this cache's failure model, without the latency
    # of a disk flush per cache write.
    tmp_path = validated.with_name(
        f"{validated.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(raw)
            fh.flush()
        # Round-10: retry-then-swallow — a lockless cross-process reader
        # mid-read used to make this replace raise immediately and drop the
        # cache write; the transient race is now ridden through, and a
        # persistent denial still lands in the same best-effort handler.
        replace_retry_on_windows(tmp_path, validated)
    except OSError as exc:  # noqa: BLE001 -- caching is best-effort
        logger.warning("%s: could not write cache %s: %s", vendor, validated, exc)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
    return raw
