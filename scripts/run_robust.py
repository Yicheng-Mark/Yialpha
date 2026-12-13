#!/usr/bin/env python
"""健壮的按-ticker 子进程分析编排器（自动杀卡死 + 重跑）。

每个 ticker 跑在独立 OS 子进程里（`python scripts/run_batch.py --tickers <T>
--workers 1`），套一层硬墙钟看门狗；一旦超时或 CPU 停滞，用 `taskkill /F /T`
杀掉整棵进程树并重试（最多 N 次）。OS 级强杀不依赖 Python 能否打断 ssl.read，
所以无论 DeepSeek(httpx) 还是 urllib 那条路卡死都能恢复。

不 import 任何 agent / dataflow 源码（遵守「铁律不改 agent」），只 subprocess
调用 scripts/run_batch.py。

背景：in-process 的 BatchRunner 把所有 ticker 跑在同一进程里，一个调用卡死
→ 整个图冻结、无法自救。本脚本把「单 ticker」下沉到独立 OS 进程，卡死即可
强杀重跑，互不影响。

用法（项目根目录）：
    python scripts/run_robust.py --tickers SNDK INTC --date 2026-07-01 --workers 2

退出码：全部成功 0；任一失败（达到 max-attempts 仍无新报告）1。
"""

from __future__ import annotations

import sys
from pathlib import Path

# Windows 控制台默认 GBK，打印 emoji/中文会触发 UnicodeEncodeError；强制 utf-8。
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if callable(_reconfigure):
        with __import__("contextlib").suppress(AttributeError, ValueError):
            _reconfigure(encoding="utf-8", errors="replace")

# 本脚本自己的目录进 sys.path（``import _bootstrap`` 用：直接运行时 sys.path[0]
# 就是它，但 spec_from_file_location 加载时不会自动加），再由共享 bootstrap 把
# **本检出**的项目根插到最前。此前这里没有锚定：从另一份检出运行时
# ``import yialpha`` 静默落到解释器里已安装（editable）的那一份，父进程与
# run_batch 子进程可能跑的是两个版本的包。
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _bootstrap  # noqa: E402

_bootstrap.bootstrap()  # 项目根 sys.path + UTF-8 控制台（Windows GBK）

# noqa: E402 — imports follow the UTF-8 reconfigure guard above; reordering would
# re-introduce UnicodeEncodeError when printing ❌/✅/中文 on a GBK Windows console.
from yialpha.cli.utils import (  # noqa: E402
    FUTURE_DATE_POLICY,
    is_canonical_ymd,
    is_future_analysis_date,
)
from yialpha.dataflows.symbol_utils import (  # noqa: E402
    is_crypto_symbol,
    is_reserved_device_name,
)
from yialpha.dataflows.utils import safe_ticker_component  # noqa: E402
from yialpha.logging_config import setup_logging  # noqa: E402

setup_logging()  # noqa: E402 — centralised logging before any other import fires

# noqa: E402 — imports follow the UTF-8 reconfigure guard above; reordering would
# re-introduce UnicodeEncodeError when printing ❌/✅/中文 on a GBK Windows console.
import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from datetime import datetime  # noqa: E402

# The child's cwd and the anchor for a relative results dir; the sys.path side
# of "run without an editable install" is ``_bootstrap.bootstrap()`` above.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

IS_WINDOWS = os.name == "nt"
# Kill the whole process tree on timeout; CREATE_NEW_PROCESS_GROUP gives a clean
# tree root so /T reliably reaches every descendant (grandchild datafetch etc.).
_CREATE_FLAGS = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WINDOWS else 0

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="按-ticker 子进程编排器：硬墙钟看门狗 + 卡死强杀 + 重跑。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--tickers", nargs="+", required=True, help="代码列表，如 SNDK INTC")
    p.add_argument("--date", required=True, help="分析日期 YYYY-MM-DD")
    p.add_argument(
        "--asset-type",
        default=None,
        choices=["stock", "crypto", "crypto_spot", "crypto_perp"],
        help="透传给 run_batch --asset-type（不传则不附加，与历史字节一致）；"
        "crypto_spot=Binance 现货，crypto_perp=Binance USDT-M 永续",
    )
    p.add_argument("--workers", type=int, default=2, help="并发子进程数 K（默认 2）")
    p.add_argument(
        "--per-ticker-timeout",
        type=float,
        default=1800.0,
        help="单 ticker 硬墙钟上限秒（默认 1800=30min，覆盖健康 ~20min + 余量）",
    )
    p.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="单 ticker 最多尝试次数（含首次，默认 3）",
    )
    p.add_argument(
        "--stall-timeout",
        type=float,
        default=0.0,
        help="CPU 停滞检测窗口秒（0=关闭，默认关；开启则窗口内 CPU 增量<阈值判卡死）",
    )
    p.add_argument(
        "--stall-cpu",
        type=float,
        default=0.5,
        help="停滞窗口内 CPU 增量阈值秒（默认 0.5；--stall-timeout>0 时生效）",
    )
    p.add_argument("--backoff", type=float, default=15.0, help="重试间退避秒（默认 15）")
    p.add_argument(
        "--no-llm-cache",
        action="store_true",
        help="禁用 per-call LLM 响应缓存（默认开）。robust 重跑默认复用缓存："
        "首跑缓存冷=字节等价；卡死重试时已完成节点按 (model+prompt+temp+tools) "
        "回放、未产出 generation 的卡死节点重新执行——正是 hang 恢复想要的行为，"
        "避免每次重试把整张图重新计费。setdefault 尊重用户在 env 里显式设的值；"
        "本 flag 强制关闭。注意：勿用于 A/B gate / DSR 多 run 分布检验（那些仍需关）",
    )
    p.add_argument(
        "--reports-root",
        # Round-10: _states_root() is the single source for the child's
        # results dir; the default reports root is its "reports" subdir.
        # Byte-identical to the old inline expression
        # ($YIALPHA_RESULTS_DIR/reports, falling back to
        # ~/.yialpha/logs/reports) — the two had drifted into duplicated
        # literals that must stay in sync by hand.
        default=str(_states_root() / "reports"),
        help="报告根目录（默认 $YIALPHA_RESULTS_DIR/reports，回退 ~/.yialpha/logs/reports）",
    )
    p.add_argument(
        "--allow-degraded",
        action="store_true",
        help="接受降级 run：把子进程的 data_vacuum_policy 降为 warn（数据真空仍产出 "
        "DEGRADED 报告而非类型化失败），且不再因核心数据降级重跑。这是旧默认行为"
        "的逃生口；默认（不开）= 质量闸门全开：真空 run 在 trader 节点抛 "
        "DataVacuumError、退出码非 0，部分降级报告也按失败重跑。",
    )
    p.add_argument(
        "--require-data-quality",
        action="store_true",
        help="（已默认开启，保留兼容；见 --allow-degraded）",
    )
    opts = p.parse_args()
    # Lower-bound validation BEFORE any pool/loop is constructed: --workers 0
    # used to escape as a bare ValueError from ThreadPoolExecutor (outside the
    # per-ticker try), and --max-attempts 0 produced a zero-iteration retry
    # loop that failed every ticker with an empty reason. p.error() exits 2
    # with a clean usage message.
    if opts.workers < 1:
        p.error(f"--workers must be >= 1 (got {opts.workers})")
    if opts.max_attempts < 1:
        p.error(f"--max-attempts must be >= 1 (got {opts.max_attempts})")
    # Round-17: the lower-bound checks below compare with 0, which NaN fails
    # and +inf passes. ``--per-ticker-timeout nan`` was accepted and
    # ``elapsed > nan`` is always False -- the wall-clock watchdog could never
    # fire; a NaN / inf backoff reached time.sleep and escaped the worker
    # thread as ValueError / OverflowError. A negative --stall-cpu never trips.
    for flag, value in (
        ("--per-ticker-timeout", opts.per_ticker_timeout),
        ("--stall-timeout", opts.stall_timeout),
        ("--stall-cpu", opts.stall_cpu),
        ("--backoff", opts.backoff),
    ):
        if not math.isfinite(value):
            p.error(f"{flag} must be a finite number (got {value})")
    if opts.stall_cpu < 0:
        p.error(f"--stall-cpu must be >= 0 (got {opts.stall_cpu})")
    if opts.per_ticker_timeout <= 0:
        p.error(f"--per-ticker-timeout must be > 0 (got {opts.per_ticker_timeout})")
    if opts.backoff < 0:
        p.error(f"--backoff must be >= 0 (got {opts.backoff})")
    if opts.stall_timeout < 0:
        p.error(f"--stall-timeout must be >= 0 (got {opts.stall_timeout})")
    # Round-10/11: a garbage --date (e.g. 2026/07/01) used to slip through as
    # an opaque string and propagate a malformed as-of through the whole graph
    # (evidence chain, regime as-of parsing) before failing mid-run. Same
    # exit convention as the numeric guards above (p.error -> exit 2 + a
    # clean usage message). The check is the SHARED canonical-ymd predicate
    # (yialpha.cli.utils.is_canonical_ymd — strftime round-trip, zero-padded
    # ISO; bare strptime accepts "2026-7-1"), the same one the web
    # /api/analyze endpoint applies, so every parent of this subprocess
    # accepts exactly what it accepts.
    if not is_canonical_ymd(opts.date):
        p.error(f"--date must be YYYY-MM-DD (got {opts.date!r})")
    # Round-18: a date after today is a usage error here, before any child
    # starts. The web endpoint already refuses it (web/app.py, ``api_analyze``:
    # ``analysis_date > datetime.now().date()`` → "analysis date cannot be in
    # the future"); this parent used to accept it and pay for the analysts on
    # every attempt before the price staleness guard turned each price call
    # into a core no-data sentinel. Same predicate, same clock, same wording
    # (yialpha.cli.utils.is_future_analysis_date).
    if is_future_analysis_date(opts.date):
        p.error(f"--date {opts.date}: {FUTURE_DATE_POLICY}")
    # Round-17 follow-up: each ticker becomes part of a log file name
    # (robust_<ticker>_<stamp>_a<n>.log). A path separator in it turned into a
    # spawn failure ("a/b"), and on Windows "BTC:USDT" wrote the log into an
    # NTFS alternate data stream of a file called "robust_BTC". Reject here,
    # with exit 2 and before any child is started, what cannot be a ticker.
    for t in opts.tickers:
        try:
            safe_ticker_component(t.strip())
        except ValueError as exc:
            p.error(f"--tickers entry {t!r} is not a usable ticker: {exc}")
        # Round-18: a Windows device name (NUL, CON, COM1, NUL.USDT, ...) is a
        # usable path component for safe_ticker_component, but no directory of
        # that name can be created on Windows -- the run is paid for and then
        # fails when its report / state-log directory is named.
        if is_reserved_device_name(t):
            p.error(
                f"--tickers entry {t!r} is not a usable ticker: reserved "
                "Windows device name; a report directory of that name cannot "
                "be created"
            )
    # Quality gate is ON by default now: the only way back to the old
    # "accept a degraded report" semantics is the explicit --allow-degraded
    # escape hatch. (--require-data-quality stays accepted as a no-op for
    # compat with existing invocations/docs.) Passing BOTH flags is a
    # contradiction — resolve loudly (allow-degraded wins, matching the
    # historical explicit-flag-beats-default rule) rather than silently.
    if opts.require_data_quality and opts.allow_degraded:
        print(
            "⚠ 同时给了 --require-data-quality 与 --allow-degraded：按 "
            "--allow-degraded（显式逃生口）执行",
            file=sys.stderr, flush=True,
        )
    opts.require_data_quality = not opts.allow_degraded
    # Round-17: one child is spawned per list entry, so a ticker named twice
    # was analyzed twice at once -- two children on one ticker's state logs
    # and caches, both worker slots spent on it, two rows in the summary.
    # run_batch / run_baseline drop duplicates (BatchRunner._dedup); same rule
    # here, and what was dropped is said.
    seen: set[str] = set()
    unique: list[str] = []
    dropped: list[str] = []
    for t in opts.tickers:
        key = t.strip().upper()
        if key in seen:
            dropped.append(t)
        else:
            seen.add(key)
            unique.append(t)
    if dropped:
        print(
            f"⚠ removed {len(dropped)} duplicate ticker(s) from --tickers: {dropped} "
            f"(each ticker is run once)",
            file=sys.stderr, flush=True,
        )
    # Surrounding whitespace is dropped here (2026-12-13): the child strips the
    # ticker before it names a report directory, so ``--tickers " NVDAUSDT "``
    # filed every report under ``NVDAUSDT_…`` while this parent looked for
    # `` NVDAUSDT _…`` — three full-billed attempts, each reported as
    # "exit 0 but no new complete_report.md".
    opts.tickers = [t.strip() for t in unique]
    # ``--reports-root`` moves the run by handing the child the PARENT of the
    # reports directory (``run_batch --out``), and the child always writes
    # ``<results root>/reports``. A reports directory with any other name
    # therefore cannot be honoured: the child would write next to it and the
    # parent would look inside it — three billed attempts, each reported as
    # "exit 0 but no new complete_report.md" (the same trap the flag had
    # before 2026-12-13, for a different reason). Refuse it up front.
    if Path(opts.reports_root).expanduser().name.lower() != "reports":
        p.error(
            f"--reports-root must be a directory named 'reports' (its parent "
            f"becomes the run's results root); got {opts.reports_root!r}"
        )
    return opts


def _reports_root(reports_root: str) -> Path:
    root = Path(reports_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _states_root() -> Path:
    """Where the CHILD actually writes ``<TICKER>/YiAlphaStrategy_logs``.

    Resolution order: this process's ``YIALPHA_RESULTS_DIR`` if exported;
    otherwise the project ``.env``'s value for the same var (parsed read-only
    via ``dotenv_values`` — the child runs ``load_dotenv(usecwd=True)`` with
    cwd=_PROJECT_ROOT, so an .env-only value is what the child actually
    writes to; the parent used to fall straight to the ``~/.yialpha/logs``
    default and read quality evidence from the wrong root); otherwise
    ``~/.yialpha/logs``. Independent of any ``--reports-root`` override,
    which only redirects report DISCOVERY (``_run_one_ticker`` decides where
    the child writes and passes that root in). With the default flags this
    equals ``reports_root.parent`` (byte-identical to the old anchoring);
    with an override it stays pinned to the run that was just executed.

    A RELATIVE value — from ``.env`` or exported — anchors to
    ``_PROJECT_ROOT``: the child's ``Path("logs")`` resolves against ITS cwd,
    and this parent fixes that cwd to _PROJECT_ROOT. (Round-11 anchored only
    the .env-derived value; an exported one was taken verbatim and resolved
    against the parent's own cwd, so launching run_robust from another
    directory had the parent read a tree the child never wrote to.)
    """
    val = os.getenv("YIALPHA_RESULTS_DIR")
    if not val:
        try:
            from dotenv import dotenv_values

            val = dotenv_values(_PROJECT_ROOT / ".env").get(
                "YIALPHA_RESULTS_DIR"
            ) or ""
        except (ImportError, OSError):
            # python-dotenv absent or .env unreadable — behave exactly like
            # the old parent (the child still resolves it itself).
            val = ""
    if not val:
        return Path.home() / ".yialpha" / "logs"
    resolved = Path(val)
    if not resolved.is_absolute():
        # A relative value — exported or from .env — is resolved by the child
        # against ITS cwd, and this parent fixes that cwd to _PROJECT_ROOT.
        # An exported relative value used to be taken verbatim and resolved
        # against the parent's own cwd, so launching run_robust from another
        # directory had the parent read a tree the child never wrote to
        # (2026-12-13: every attempt "exit 0 but no new complete_report.md").
        return (_PROJECT_ROOT / resolved).resolve()
    return resolved


def _report_dir_re(ticker: str):
    """Round-13: glob "{ticker}_*" 前缀碰撞收紧 —— "*" 也匹配下划线，FOO 会串列
    FOO_BAR_* 的目录。写侧固定 ``<TICKER>_<YYYYMMDD>_<HHMMSS>``
    （trading_graph.save_reports），按 fullmatch 钉住形状。"""
    return re.compile(rf"{re.escape(ticker)}_\d{{8}}_\d{{6}}")


def _complete_mtime(reports_root: Path, ticker: str) -> float:
    """该 ticker 现存报告中 complete_report.md 的最新 mtime（无则 0）。

    用 complete_report.md 的 mtime（而非目录 mtime）做快照：它在 propagate 末尾
    最后写出，mtime>快照 才代表「本次新产出了一份完整报告」。
    """
    newest = 0.0
    stamp_re = _report_dir_re(ticker)
    for d in reports_root.glob(f"{ticker}_*"):
        if stamp_re.fullmatch(d.name) is None:
            continue
        cr = d / "complete_report.md"
        if cr.is_file():
            with contextlib.suppress(OSError):
                newest = max(newest, cr.stat().st_mtime)
    return newest


def _find_new_report(reports_root: Path, ticker: str, pre_mtime: float) -> Path | None:
    """找一份 mtime 比 pre_mtime 新且含 complete_report.md 的 <TICKER>_<stamp>/。

    mtime 打平时取目录名靠后的那个（时间戳更晚）：``Path.glob`` 的遍历顺序
    属于文件系统（NTFS 按名字、ext4 两者都不是），不拿它定胜负。
    """
    best: Path | None = None
    best_mtime = pre_mtime
    stamp_re = _report_dir_re(ticker)
    for d in reports_root.glob(f"{ticker}_*"):
        if stamp_re.fullmatch(d.name) is None:
            continue
        cr = d / "complete_report.md"
        if not cr.is_file():
            continue
        with contextlib.suppress(OSError):
            m = cr.stat().st_mtime
            newer = m > best_mtime if best is None else (m, d.name) > (best_mtime, best.parent.name)
            if newer:
                best_mtime, best = m, cr
    return best


#: Exit code of a child that rejected its own arguments (argparse, and
#: BatchInputError in run_batch). Nothing a retry can change.
_USAGE_ERROR_EXIT = 2


#: The two lines the orchestrator itself writes at the top of every child log
#: (the command echo and the run parameters). They are not the child's output.
_LOG_HEADER_PREFIXES = ("$ ", "# cwd=")


def _last_log_line(log_path: Path, limit: int = 200) -> str:
    """子进程日志里最后一行非空文本（截到 ``limit`` 个字符）；读不到则空串。

    编排器自己写在日志开头的两行（``$ <命令>`` / ``# cwd=…``）不算子进程的输出：
    子进程一行都没打就崩了的时候，最后一行非空文本就是这两行，把它当成「原因」
    会误导——这种情况返回空串，调用方印 ``see log``。
    """
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 4096))  # the last 4 KiB, not past the end
            tail = fh.read(4096)
    except OSError:
        return ""
    for line in reversed(tail.decode("utf-8", errors="replace").splitlines()):
        if line.strip() and not line.startswith(_LOG_HEADER_PREFIXES):
            return line.strip()[:limit]
    return ""


def _core_sentinel_count(
    states_root: Path, ticker: str, date: str
) -> int | None:
    """Read the finished run's data_quality block; None when unavailable.

    ``full_states_log_<date>[_perp|_spot].json`` (written atomically by the
    graph before complete_report.md) carries
    ``data_quality.core_sentinel_count`` — how many CORE categories degraded
    to NO_DATA_AVAILABLE during the run. This distinguishes a fully-fed
    report from a data-vacuum HOLD: a brand-new complete_report.md alone no
    longer proves the run actually had data. The filename carries a venue
    suffix for crypto runs (perp/spot are separate files now), so resolve
    by glob and take the NEWEST match for the date instead of constructing
    the exact name. Returns None when no log is found/unreadable or predates
    the data_quality field (older runs) — unknown, not zero.

    *states_root* is the child's ACTUAL results dir (where
    ``<TICKER>/YiAlphaStrategy_logs`` lives), NOT derived from --reports-root:
    an operator overriding --reports-root to a copied directory for offline
    comparison must not decouple the DEGRADED evidence from the run that was
    just executed — under the old ``reports_root.parent`` anchoring every
    attempt read None and strict mode burned all retries on phantom DEGRADED
    verdicts despite clean reports.
    """
    log = _newest_states_log(states_root, ticker, date)
    if log is None:
        return None
    try:
        data = json.loads(log.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    block = data.get("data_quality") or {}
    count = block.get("core_sentinel_count")
    return count if isinstance(count, int) else None


#: Directory (under ``<results>/<TICKER>/``) the graph writes its state logs to.
_LOG_DIR = "YiAlphaStrategy_logs"


def _newest_states_log(states_root: Path, ticker: str, date: str) -> Path | None:
    """该 (ticker, date) 最新的一份 ``full_states_log_<date>*.json``；没有则 None。

    文件名带 venue 后缀（perp / spot 各一份），所以按 glob 取 mtime 最新的。
    mtime 打平时取文件名靠后的那个——glob 的遍历顺序属于文件系统（NTFS 按
    名字、ext4 两者都不是），不拿它定胜负。
    """
    best: Path | None = None
    best_key: tuple[float, str] | None = None
    for p in (states_root / ticker / _LOG_DIR).glob(f"full_states_log_{date}*.json"):
        try:
            key = (p.stat().st_mtime, p.name)
        except OSError:
            continue
        if best_key is None or key > best_key:
            best, best_key = p, key
    return best


def _newest_log_mtime(states_root: Path, ticker: str, date: str) -> float:
    """该 (ticker, date) 最新状态日志的 mtime（没有日志则 0.0）。"""
    log = _newest_states_log(states_root, ticker, date)
    try:
        return log.stat().st_mtime if log is not None else 0.0
    except OSError:
        return 0.0


def _read_run_profile(states_root: Path, ticker: str, date: str) -> dict:
    """这次运行解析到的资产类别，和核心数据没拿到的类目——给 DEGRADED 的提示用。

    读的是与 :func:`_core_sentinel_count` 同一份日志；读不到、解析不了或结构
    不对时返回空 dict（调用方就不出提示，行为与今天一致）。
    """
    log = _newest_states_log(states_root, ticker, date)
    if log is None:
        return {}
    try:
        data = json.loads(log.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    events = (data.get("data_quality") or {}).get("sentinels") or []
    methods = sorted({
        str(e.get("method")) for e in events
        if isinstance(e, dict) and e.get("kind") in ("no_data", "core_error")
    })
    return {"asset_type": data.get("asset_type"), "methods": methods}


def _degraded_hint(profile: dict, ticker: str) -> tuple[str, bool]:
    """(提示文本, 是否确定性失败——重跑结果相同)。

    ``auto`` 永远不会解析出 ``crypto_perp`` / ``crypto_spot``：没带
    ``--asset-type`` 的 ``NVDAUSDT`` 这类 Binance 永续会按旧赛道 ``crypto``
    （Yahoo 工具）跑，而 Yahoo 根本没有它的行情——价格类目全是核心哨兵，
    每次尝试都 DEGRADED，重试只是把同样的失败再跑两遍（2026-11-29 实测：
    两个 ticker 各白跑 3 次）。认出这个形状就不再重试，并说清楚该带哪个参数。
    「Yahoo 有它的行情」用闸门自己的币种规则判（``is_crypto_symbol``：
    白名单里的币，任何拼写——``BTC`` / ``BTCUSD`` / ``BTCUSDT`` / ``BTC-USD``）。
    此前这里写的是 ``normalize_symbol(ticker) != ticker``：它只认出会被改写
    的拼写，于是 ``BTC-USD`` / ``ETH-USD``（Yahoo 自己的写法）被当成「Yahoo
    没有它」，一次瞬时失败就不重试，还提示该加 ``--asset-type crypto_perp``。
    """
    asset_type = str(profile.get("asset_type") or "")
    methods = [str(m) for m in profile.get("methods") or []]
    if not asset_type:
        return "", False
    try:
        yahoo_knows_it = is_crypto_symbol(ticker)
    except Exception:  # noqa: BLE001 -- a hint must never break the verdict
        yahoo_knows_it = True
    if asset_type == "crypto" and not yahoo_knows_it and "get_stock_data" in methods:
        return (
            f"{ticker} 按资产类别 crypto（Yahoo 工具）运行：没带 --asset-type，"
            "而 auto 不会解析出 crypto_perp / crypto_spot，Yahoo 也没有它的行情。"
            "Binance 永续请加 --asset-type crypto_perp（现货 crypto_spot）；"
            "同样的原因重跑结果相同",
            True,
        )
    parts = [f"资产类别 {asset_type}"]
    if methods:
        parts.append("没拿到数据的类目: " + ", ".join(methods))
    return "；".join(parts), False


def _kill_tree(pid: int) -> bool:
    """强杀整棵进程树（Windows: taskkill /F /T /PID；POSIX: kill -9 进程组）。

    Returns whether the kill plausibly LANDED (True) or the target was
    already gone (False — Windows taskkill exit 128 / POSIX ESRCH). The
    watchdog uses that to attribute the attempt: "killed" vs "exited on
    its own inside the poll→kill race window" (its old rc==0 heuristic
    misread a natural crash in that window as a kill). Indeterminate
    failures (access denied etc.) conservatively return True — mistaking
    a real kill for a natural exit would evaluate a half-killed attempt
    as finished.
    """
    if IS_WINDOWS:
        # /F 强制 /T 含所有子进程。Exit codes: 0 = killed, 128 = process
        # not found (already exited); anything else — assume the kill landed.
        rc = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        return rc != 128
    try:
        os.killpg(os.getpgid(pid), 9)  # type: ignore[attr-defined]
        return True
    except ProcessLookupError:
        return False
    except OSError:
        # EPERM 等：结果不确定——不当成「已自然退出」。
        return True


def _reap(proc: subprocess.Popen, label: str, timeout: float = 30.0) -> None:
    """等被强杀的子进程退出；30s 仍不退则升级 proc.kill() 强 reap。

    ``proc.wait(timeout=...)`` 在子进程无视 kill（如抓数据的孙进程占着管道
    不放）时会抛 ``TimeoutExpired``。若不捕获，该异常会窜出
    ``_run_one_ticker`` → ``ThreadPoolExecutor`` → ``fut.result()`` → 整个
    编排器崩溃，丢失所有其它 ticker 已完成的结果。这里捕获后升级强杀并
    无条件 reap，让重试循环继续。
    """
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(
            f"[{label}] child did not exit within {timeout:.0f}s after kill; "
            f"force-killing and reaping",
            file=sys.stderr,
            flush=True,
        )
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        # 无 timeout 充分 reap，避免僵尸；此分支下进程已不可恢复。
        with contextlib.suppress(Exception):  # noqa: BLE001 -- best-effort reap
            proc.wait()


def _cpu_seconds(pid: int) -> float | None:
    """子进程累计 CPU 秒（PowerShell Get-Process；不可用/已退出返回 None）。"""
    if not IS_WINDOWS:
        return None
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).CPU"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        return float(out) if out else None
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


# ---- Ctrl+C / abort tracking ------------------------------------------------
# Default Ctrl+C behaviour hangs for up to per_ticker_timeout: the `with
# ThreadPoolExecutor` form runs shutdown(wait=True) in __exit__, which joins
# worker threads stuck in time.sleep(5)/proc.poll() (non-interruptible on
# Windows), while the CREATE_NEW_PROCESS_GROUP children ignore Ctrl+C and keep
# burning API quota. main() breaks this by (a) killing every active child and
# (b) setting _abort before shutdown joins — each worker's proc.poll() then
# turns non-None, its watchdog loop exits, and shutdown rejoins in seconds.
_abort = threading.Event()
_active_procs: list[subprocess.Popen] = []
_active_lock = threading.Lock()


def _register_proc(proc: subprocess.Popen) -> None:
    with _active_lock:
        _active_procs.append(proc)


def _unregister_proc(proc: subprocess.Popen) -> None:
    # already removed (Ctrl+C handler killed and cleared it) is harmless.
    with _active_lock, contextlib.suppress(ValueError):
        _active_procs.remove(proc)


def _kill_all_active() -> None:
    """Kill every registered child process tree (Ctrl+C / abort path)."""
    with _active_lock:
        procs = list(_active_procs)
    for proc in procs:
        if proc.poll() is None:
            _kill_tree(proc.pid)


def _apply_robust_llm_cache(child_env: dict, no_llm_cache: bool) -> None:
    """Set ``YIALPHA_LLM_CACHE`` on a robust child subprocess env, in place.

    Default-on for hang-recovery: a retry replays the completed nodes' cached
    LLM generations and only re-bills the call that actually hung (which never
    produced a generation, so it was never cached). First attempt is a cache
    miss → byte-equivalent to running with the cache off. ``--no-llm-cache``
    forces it off. A user who already exported ``YIALPHA_LLM_CACHE`` is
    respected (``setdefault``) unless ``--no-llm-cache`` explicitly overrides —
    run_robust is live single-config analysis, not an A/B-gate / DSR
    distribution measurement, so the response_cache distribution caveat does
    not apply.
    """
    if no_llm_cache:
        child_env["YIALPHA_LLM_CACHE"] = "false"
    else:
        child_env.setdefault("YIALPHA_LLM_CACHE", "true")


def _same_dir(a: Path, b: Path) -> bool:
    """两个路径指向同一目录吗（展开 ~、解析、按平台折叠大小写）。"""
    try:
        left = os.path.normcase(str(a.expanduser().resolve()))
        right = os.path.normcase(str(b.expanduser().resolve()))
    except OSError:
        return False
    return left == right


def _run_results_root(reports_root: str | Path) -> Path:
    """本次运行的结果根目录：报告在它下面的 ``reports/``，robust 日志在 ``robust/``。

    与 ``_run_one_ticker`` 同一条规则：默认 ``--reports-root`` 时就是
    ``_states_root()``；指到别处时子进程跟着写过去（``--out``），根目录变成该
    路径的上一级。只用来决定摘要行怎么印路径，不建目录。
    """
    root = Path(reports_root).expanduser()
    default_states = Path(_states_root())
    return default_states if _same_dir(root, default_states / "reports") else root.parent


def _display_path(path: str | Path | None, root: Path) -> str:
    """摘要行里印的路径：在 ``root`` 之下印相对路径，否则原样。

    摘要表会原样显示在网页任务页上，开发机的绝对路径对读的人没有意义。
    ``result["report_path"]`` / ``result["log_path"]`` 保持绝对值不变——只有印
    出来的这一行变。
    """
    text = str(path)
    if path is None:
        return text
    try:
        relative = Path(text).expanduser().resolve().relative_to(
            root.expanduser().resolve()
        )
    except (OSError, ValueError):
        return text
    return relative.as_posix() if relative.parts else text


def _lookup_ticker(ticker: str) -> str:
    """子进程落盘时使用的拼写：``require_supported_market`` 的清洗规则
    （去空白、转大写、去掉结尾的 ``+``）——``BatchRunner.run`` 用同一条规则
    命名报告目录和状态日志目录。本编排器把用户的原拼写交给子进程、自己按
    清洗后的拼写去找产物，两边在大小写敏感的文件系统上才对得上。"""
    return ticker.strip().upper().rstrip("+")


def _run_one_ticker(ticker: str, date: str, opts: argparse.Namespace) -> dict:
    """单 ticker 的「启动子进程 → 看门狗 → 杀/重试」循环。返回结果 dict。"""
    reports_root = _reports_root(opts.reports_root)
    log_dir = reports_root.parent / "robust"
    log_dir.mkdir(parents=True, exist_ok=True)
    # 子进程写在哪、本进程就去哪找。默认两者一致；``--reports-root`` 指到别处
    # 时子进程也跟着写过去（2026-12-13 之前只改了「找」的位置：子进程仍写
    # 默认目录，每次尝试都以 "exit 0 but no new complete_report.md" 收场，
    # 白跑满 --max-attempts）。
    default_states = Path(_states_root())
    child_results_override: list[str] = []
    if _same_dir(reports_root, default_states / "reports"):
        states_root = default_states
    else:
        states_root = reports_root.parent
        child_results_override = ["--out", str(states_root)]
    lookup = _lookup_ticker(ticker)

    result = {
        "ticker": ticker,
        "ok": False,
        "attempts": 0,
        "reason": "",
        "report_path": None,
        "log_path": None,
    }

    cmd_base = [
        sys.executable,
        str(_PROJECT_ROOT / "scripts" / "run_batch.py"),
        "--tickers",
        ticker,
        "--date",
        date,
        "--workers",
        "1",
        "--no-progress",
    ] + child_results_override
    # Only forward --asset-type when explicitly set, so a normal run's cmd_base
    # stays byte-identical to the historical watchdog contract (no extra argv).
    if getattr(opts, "asset_type", None):
        cmd_base += ["--asset-type", opts.asset_type]
    # 可测试性 hook：用自定义脚本替换 run_batch 子进程（默认关 = 字节等价）。
    # 用于韧性测试：注入确定崩溃的 crasher 验证看门狗 + 重试契约。
    _child_script = os.environ.get("YIALPHA_ROBUST_CHILD_SCRIPT")
    if _child_script:
        cmd_base = [sys.executable, _child_script] + cmd_base[2:]

    for attempt in range(1, opts.max_attempts + 1):
        if _abort.is_set():
            break  # Ctrl+C during a prior attempt: stop launching fresh children
        result["attempts"] = attempt
        pre_mtime = _complete_mtime(reports_root, lookup)
        # 本次尝试之前该 (ticker, date) 最新状态日志的 mtime：之后没有更新的日志
        # 落盘，磁盘上留的就是更早那次运行的证据，不能拿来给这次尝试定级。
        pre_log_mtime = _newest_log_mtime(states_root, lookup, date)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"robust_{ticker}_{stamp}_a{attempt}.log"
        result["log_path"] = log_path

        # 子进程 env：cwd=项目根让 .env 自动加载。
        child_env = os.environ.copy()
        child_env.setdefault("YIALPHA_URLOPEN_HARD_TIMEOUT_S", "20")
        child_env.setdefault("YIALPHA_FAULT_DUMP_S", "0")
        # Hang-recovery，与 _apply_robust_llm_cache 同一动机：半开 LLM 连接默认
        # 无限空转，只能等 OS 级看门狗把整个 attempt 杀掉重来；120s 读超时把它
        # 变成 APITimeoutError → SDK 内置重试秒级恢复。健康网络下永不触发 =
        # 字节等价，只改失败路径的恢复速度。setdefault — 用户显式导出的
        # YIALPHA_LLM_TIMEOUT_S（含 0=显式关闭）优先。
        child_env.setdefault("YIALPHA_LLM_TIMEOUT_S", "120")
        # Binance 行情走的是另一条传输层，同样的道理（2026-12-13）：经代理新建
        # 一次 TLS 连接通常 0.45 秒，坏的时候 4–6 秒；包内默认不重试、不复用
        # 连接，一次分析要握手十几次，核心腿撞上一次就整单 DEGRADED（11-29 晚
        # 实测 9 次尝试 7 次）。子进程默认开两次重试 + 连接复用；显式导出的值
        # 优先，包内默认值不变（不重试 = 原样抛，与其余入口字节等价）。
        child_env.setdefault("YIALPHA_BINANCE_HTTP_RETRIES", "2")
        child_env.setdefault("YIALPHA_BINANCE_HTTP_KEEPALIVE", "true")
        # --allow-degraded opts the child's data-vacuum gate down to warn as
        # well: without this the child would still raise DataVacuumError at the
        # trader node and never produce the degraded report the operator asked
        # to keep. setdefault — an explicit env var wins over the flag.
        if opts.allow_degraded:
            if attempt == 1 and os.environ.get("YIALPHA_DATA_VACUUM_POLICY"):
                # 导出的值优先（setdefault）；静默失效会让人以为闸门已降。
                print(
                    f"[{ticker}] ⚠ --allow-degraded：环境里已有 "
                    f"YIALPHA_DATA_VACUUM_POLICY={os.environ['YIALPHA_DATA_VACUUM_POLICY']!r}，"
                    "环境变量优先，子进程的数据真空闸门不会降为 warn",
                    file=sys.stderr, flush=True,
                )
            child_env.setdefault("YIALPHA_DATA_VACUUM_POLICY", "warn")
        # 让 run_batch 子进程 stdout/stderr 实时 flush：崩溃 traceback 不会闷在块缓冲里
        # 丢失（AAPL#1 偶发崩溃时 a1 日志只剩 7 行就是这个盲区）。字节等价——只改
        # flush 时机，不改输出内容；run_batch 的 LLM 决策不读自己的 stdout。
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        # Pin parent and child to the SAME states root: the parent reads
        # quality evidence via _states_root() (which resolves .env-only
        # values), while the child resolves its results dir through
        # load_dotenv(usecwd=True) — an .env-only YIALPHA_RESULTS_DIR used
        # to make the two sides disagree (parent read ~/.yialpha/logs,
        # child wrote the .env path; _core_sentinel_count then found no
        # readable log and the run was marked "quality unknown"). setdefault:
        # an exported var wins, and a .env-only value equals what the child
        # would resolve anyway (load_dotenv never overrides an inherited
        # var; the sole package consumer reads it via os.getenv with the
        # same default, so set-vs-unset is indistinguishable).
        child_env.setdefault("YIALPHA_RESULTS_DIR", str(_states_root()))
        _apply_robust_llm_cache(child_env, opts.no_llm_cache)

        print(
            f"[{ticker}] ▶️ attempt {attempt}/{opts.max_attempts} → "
            f"log {log_path.name}",
            flush=True,
        )
        t0 = time.time()
        kill_reason = ""
        kill_landed = False
        try:
            with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
                logf.write(
                    f"$ {' '.join(cmd_base)}\n# cwd={_PROJECT_ROOT} "
                    f"per_ticker_timeout={opts.per_ticker_timeout}s "
                    f"stall_timeout={opts.stall_timeout}s\n"
                )
                logf.flush()
                # Windows: CREATE_NEW_PROCESS_GROUP gives a clean tree root so
                # taskkill /T reaches every descendant. POSIX: start_new_session
                # puts the child in its own process group so os.killpg() below
                # kills the child tree and NOT this orchestrator (without it the
                # child shares our pgid and the watchdog would suicide). Each
                # kwarg is platform-only — Popen rejects start_new_session on
                # Windows and creationflags is a no-op 0 on POSIX — so the
                # Windows argv/flags stay byte-identical to the old behavior.
                if IS_WINDOWS:
                    proc = subprocess.Popen(
                        cmd_base,
                        cwd=str(_PROJECT_ROOT),
                        env=child_env,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        creationflags=_CREATE_FLAGS,
                    )
                else:
                    proc = subprocess.Popen(
                        cmd_base,
                        cwd=str(_PROJECT_ROOT),
                        env=child_env,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                _register_proc(proc)  # so the Ctrl+C handler can reach this child
        except OSError as exc:
            result["reason"] = f"spawn_failed: {exc}"
            break

        # —— 看门狗循环 ——
        # Only sample CPU when stall detection is on (the sole reader of
        # win_start[1] is the `if opts.stall_timeout > 0` block below). With it
        # off (the default), each _cpu_seconds call spawns a PowerShell process
        # (0.5–2s cold start) per attempt whose result is never read.
        win_start = (
            time.time(),
            _cpu_seconds(proc.pid) if opts.stall_timeout > 0 else None,
        )
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            elapsed = time.time() - t0
            # 硬墙钟
            if elapsed > opts.per_ticker_timeout:
                kill_reason = (
                    f"wall_clock {elapsed:.0f}s > {opts.per_ticker_timeout:.0f}s"
                )
                kill_landed = _kill_tree(proc.pid)
                _reap(proc, ticker)
                break
            # CPU 停滞（可选）
            if opts.stall_timeout > 0:
                now = time.time()
                if now - win_start[0] >= opts.stall_timeout:
                    cpu_now = _cpu_seconds(proc.pid)
                    if cpu_now is not None and win_start[1] is not None:
                        delta = cpu_now - win_start[1]
                        if delta < opts.stall_cpu:
                            kill_reason = (
                                f"cpu stall: {delta:.2f}s over "
                                f"{opts.stall_timeout:.0f}s window"
                            )
                            kill_landed = _kill_tree(proc.pid)
                            # Mirror the wall-clock kill path: _reap catches the
                            # TimeoutExpired that proc.wait(timeout=30) raises when
                            # a killed grandchild (the ssl.read hang case) still
                            # holds the stdout pipe, escalates to proc.kill(), and
                            # unconditionally reaps. A bare proc.wait(timeout=30)
                            # here would let that exception escape _run_one_ticker
                            # → the pool → fut.result(), dropping this ticker's
                            # result and skipping its remaining retries.
                            _reap(proc, ticker)
                            break
                    win_start = (now, cpu_now)
            time.sleep(5)

        # Child has exited (or was killed+reaped above): drop it from the active
        # set so the Ctrl+C handler no longer targets it. Done before the result
        # verdict so an exception in the verdict block cannot leak a stale entry.
        _unregister_proc(proc)
        rc = proc.returncode
        wall = time.time() - t0

        # Conditional chain (no in-place kill_reason rewrite): raced means the
        # child exited on its own inside the poll→kill window, so the kill
        # never landed (taskkill 128 / ESRCH) and returncode is the child's
        # own. A clean exit (rc=0) with a fresh report is a finished attempt,
        # not a kill: evaluate it normally instead of retrying (the old code
        # burned the attempt — and on the last one failed the ticker outright
        # — while a complete report sat on disk). A natural CRASH (rc!=0) in
        # the same window used to be misreported as "killed"; it now flows to
        # the exit-N branch with its own code. The `rc == 0` half is
        # belt-and-braces for a kill that landed while the child
        # simultaneously exited cleanly — a complete report on disk still
        # means a finished attempt.
        raced = bool(kill_reason) and (not kill_landed or rc == 0)
        if raced:
            print(
                f"[{ticker}] ⚠️ kill raced with natural exit ({kill_reason}); "
                f"rc={rc} — evaluating attempt normally",
                flush=True,
            )
        if kill_reason and not raced:
            print(
                f"[{ticker}] ⚠️ killed attempt {attempt}: {kill_reason} (wall {wall:.0f}s)",
                flush=True,
            )
            # The summary table prints result["reason"]; without this the row
            # showed "" (first attempt) or the PREVIOUS attempt's stale reason
            # while the decisive failure was the timeout/stall kill.
            result["reason"] = f"killed: {kill_reason} (wall {wall:.0f}s)"
        elif rc == 0:
            new_report = _find_new_report(reports_root, lookup, pre_mtime)
            if new_report:
                # A new report exists — but did the run actually HAVE data?
                # core_sentinel_count > 0 means core categories degraded to
                # NO_DATA_AVAILABLE (a data-vacuum HOLD). Default semantics
                # stay "ok" (exit-code contract unchanged); the run is marked
                # DEGRADED so the summary shows it. --require-data-quality
                # escalates it to a failure + retry for operators who would
                # rather re-pull than keep an empty report.
                # sentinels is None when the evidence itself is unavailable
                # (missing/unreadable log, or a run predating the
                # data_quality field) — unknown, not zero. Strict mode cannot
                # verify quality then, so it retries; default mode stays ok
                # but says "unknown" instead of silently looking verified.
                # 报告落盘了，状态日志却没更新：磁盘上是更早那次运行的证据
                # （这次尝试的日志写入失败，或被别的 venue 的运行抢了最新）。
                # 拿它定级会把降级的尝试判成干净、或反过来——按「证据不可用」走。
                log_predates_attempt = bool(pre_log_mtime) and (
                    _newest_log_mtime(states_root, lookup, date) <= pre_log_mtime
                )
                sentinels = (
                    None if log_predates_attempt
                    else _core_sentinel_count(states_root, lookup, opts.date)
                )
                if sentinels is None:
                    if opts.require_data_quality:
                        result["degraded"] = True
                        result["reason"] = (
                            "DEGRADED: data-quality evidence unavailable ("
                            + ("the state log on disk predates this attempt"
                               if log_predates_attempt else
                               "no readable data_quality block in full_states_log")
                            + f") (wall {wall:.0f}s) → retry (--require-data-quality)"
                        )
                        print(
                            f"[{ticker}] ⚠️ attempt {attempt}: {result['reason']}",
                            flush=True,
                        )
                    else:
                        result["ok"] = True
                        result.pop("degraded", None)
                        result["report_path"] = new_report
                        result["reason"] = f"ok (quality unknown; wall {wall:.0f}s)"
                        print(
                            f"[{ticker}] ✅ attempt {attempt} done in {wall:.0f}s → "
                            f"{new_report} — data-quality evidence unavailable "
                            "(older run log?)",
                            flush=True,
                        )
                        break
                elif sentinels:
                    result["degraded"] = True
                    result["reason"] = (
                        f"DEGRADED: {sentinels} core data sentinel(s) "
                        f"(wall {wall:.0f}s)"
                    )
                    # 说清楚是哪一类没数据、按什么资产类别跑的；认出「永续按
                    # 旧赛道 crypto 跑」这个确定性失败就不再重试。
                    hint, deterministic = _degraded_hint(
                        _read_run_profile(states_root, lookup, opts.date), lookup,
                    )
                    if hint:
                        result["reason"] += f" — {hint}"
                    if opts.require_data_quality and deterministic:
                        result["reason"] += " → 不重试（确定性失败）"
                        print(
                            f"[{ticker}] ⚠️ attempt {attempt}: {result['reason']}",
                            flush=True,
                        )
                        break
                    if opts.require_data_quality:
                        result["reason"] += " → retry (--require-data-quality)"
                        print(
                            f"[{ticker}] ⚠️ attempt {attempt}: {result['reason']}",
                            flush=True,
                        )
                    else:
                        result["ok"] = True
                        result["report_path"] = new_report
                        print(
                            f"[{ticker}] ⚠️ DEGRADED done in {wall:.0f}s → "
                            f"{new_report} — {sentinels} core category(ies) had "
                            f"NO data (see data_quality in full_states_log)",
                            flush=True,
                        )
                        break
                else:
                    result["ok"] = True
                    # Round-8: a DEGRADED marker set by an earlier attempt
                    # must not survive into a CLEAN retry's result dict —
                    # downstream JSON consumers would read the contradictory
                    # ok=True + degraded=True pair.
                    result.pop("degraded", None)
                    result["report_path"] = new_report
                    result["reason"] = f"ok (wall {wall:.0f}s)"
                    print(
                        f"[{ticker}] ✅ attempt {attempt} done in {wall:.0f}s → {new_report}",
                        flush=True,
                    )
                    break
            else:
                # 退出码 0 但没产出新报告：视为失败重跑。
                # Round-17: these two lines used to run after a strict DEGRADED
                # verdict too (those branches retry instead of breaking), so the
                # summary said "exit 0 but no new complete_report.md" for a run
                # that HAD written a report -- only its data was degraded.
                result["reason"] = "exit 0 but no new complete_report.md"
                print(f"[{ticker}] ⚠️ {result['reason']} → retry", flush=True)
        elif rc == _USAGE_ERROR_EXIT:
            # Round-17 follow-up: exit 2 means the child refused its arguments
            # (an unsupported market, a malformed date). It used to be retried
            # like a crash -- the full --max-attempts with every backoff -- and
            # the summary said only "exit 2", leaving the reason in the log.
            result["reason"] = (
                f"exit 2 (the child rejected its arguments; not retried): "
                f"{_last_log_line(log_path) or 'see log'}"
            )
            print(f"[{ticker}] ❌ attempt {attempt} {result['reason']}", flush=True)
            break
        else:
            # Round-18: on the FINAL attempt the reason carries the child's last
            # log line (the traceback's last line, usually the error). A bare
            # "exit 1" is all the summary row, the web task page and the JSON
            # consumers used to get -- the reason sat in a log nobody opened.
            # Earlier attempts keep the bare code: they still print "→ retry".
            result["reason"] = (
                f"exit {rc}: {_last_log_line(log_path) or 'see log'}"
                if attempt == opts.max_attempts
                else f"exit {rc}"
            )
            print(
                f"[{ticker}] ⚠️ attempt {attempt} failed (exit {rc}, wall {wall:.0f}s) → retry",
                flush=True,
            )

        # Round-17: the abort flag was only read at the top of the next
        # iteration, i.e. AFTER the backoff. Once main()'s Ctrl+C handler has
        # killed the children, a worker still slept ``--backoff`` (15 s by
        # default) before noticing, and pool.shutdown(wait=True) sat it out.
        if _abort.is_set():
            break
        if attempt < opts.max_attempts:
            print(f"[{ticker}] ⏳ backoff {opts.backoff:.0f}s before retry…", flush=True)
            time.sleep(opts.backoff)

    return result


def main() -> int:
    opts = _parse_args()

    print(
        f"🛡️ robust orchestrator | tickers={opts.tickers} date={opts.date} "
        f"workers={opts.workers} per_ticker_timeout={opts.per_ticker_timeout:.0f}s "
        f"max_attempts={opts.max_attempts} stall_timeout={opts.stall_timeout:.0f}s"
    )

    results: list[dict] = []
    # Manage the pool manually (not `with`) so a KeyboardInterrupt can kill every
    # in-flight child BEFORE shutdown joins the worker threads. With the default
    # `with` form, __exit__'s shutdown(wait=True) would run first, joining threads
    # stuck in time.sleep(5)/proc.poll() (non-interruptible on Windows) while the
    # CREATE_NEW_PROCESS_GROUP children ignore Ctrl+C and keep running — a hang
    # of up to per_ticker_timeout (default 1800s). Here the except kills children
    # first; worker threads then see proc.poll() turn non-None, exit their
    # watchdog loop, and shutdown(wait=True) in finally rejoins within seconds.
    pool = ThreadPoolExecutor(max_workers=opts.workers)
    try:
        futs = {
            pool.submit(_run_one_ticker, t, opts.date, opts): t for t in opts.tickers
        }
        for fut in as_completed(futs):
            ticker = futs[fut]
            # 一个 ticker 的看门狗循环抛异常（如 _reap 之外的未预期错误，或线程内
            # SystemExit）绝不能炸掉整批：构造一个失败 result，对齐 in-process
            # BatchRunner 已有的容错风格，让其它 ticker 的成果照样落盘/汇报。
            # 关键：用 BaseException 而非 Exception —— SystemExit 继承 BaseException
            # 而非 Exception，若不捕获会传播出 try/finally，跳过末尾的汇总表打印
            # （表现为「没重试、没汇总就退出」）。KeyboardInterrupt 单独 re-raise，
            # 交给外层 except KeyboardInterrupt 做 _abort + 杀子清理。
            try:
                results.append(fut.result())
            except KeyboardInterrupt:
                raise
            except BaseException as exc:  # noqa: BLE001 -- isolate per-ticker failure
                print(
                    f"[{ticker}] ❌ orchestrator error: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
                results.append({
                    "ticker": ticker,
                    "ok": False,
                    "attempts": 0,
                    "reason": f"orchestrator_error: {exc!r}",
                    "report_path": None,
                    "log_path": None,
                })
    except KeyboardInterrupt:
        _abort.set()  # stop workers mid-retry from launching fresh children
        _kill_all_active()
        print(
            "\n🛑 已中断：已强杀所有活跃子进程，等待工作线程退出…",
            file=sys.stderr, flush=True,
        )
    finally:
        pool.shutdown(wait=True)

    results.sort(key=lambda r: opts.tickers.index(r["ticker"]))
    ok = sum(1 for r in results if r["ok"])

    # Exit code vs the REQUESTED ticker set, not the completed subset: after
    # a Ctrl+C abort the futures that never finished have no entry in
    # `results` at all, so `ok == len(results)` compared a half-finished
    # batch against itself and reported the abort as success (exit 0). A
    # CI wrapper reads only this code — it must see the missing tickers.
    missing = len(opts.tickers) - len(results)
    if missing > 0:
        not_run = [t for t in opts.tickers if t not in {r["ticker"] for r in results}]
        print(
            f"\n⚠ {missing} 个 ticker 未完成（中断/编排失败，未运行）: "
            f"{', '.join(not_run)}",
            file=sys.stderr, flush=True,
        )
    print(f"\n=== 健壮编排完成：{ok}/{len(opts.tickers)} 成功 ===")
    print(f"{'ticker':<10} {'状态':<6} {'尝试':>4}  {'报告/原因'}")
    # 报告路径和 ``log=`` 路径按本次运行的结果根印相对路径（之前是开发机上的
    # 绝对路径，而这张表会原样显示在网页上）；不在该根下的照旧印绝对路径。
    results_root = _run_results_root(opts.reports_root)
    for r in results:
        status = "✅" if r["ok"] else "❌"
        if r["ok"]:
            detail = _display_path(r["report_path"], results_root)
            # --allow-degraded 放行的降级运行、以及证据不可用的运行：状态列是
            # ✅，原因写在报告路径后面——之前只印路径，看上去和干净的运行一样。
            reason = str(r.get("reason") or "")
            if r.get("degraded") or "quality unknown" in reason:
                detail += f"  ⚠️ {reason}"
        else:
            detail = (
                f"{r['reason']} (log={_display_path(r['log_path'], results_root)})"
            )
        print(f"{r['ticker']:<10} {status:<6} {r['attempts']:>4}  {detail}")

    return 0 if ok == len(opts.tickers) else 1


if __name__ == "__main__":
    sys.exit(main())
