#!/usr/bin/env python
"""一键执行脚本：把 Phase 0/1/3/4 串起来跑真实回测。

用法（在项目根目录）：
    # -1) 起飞检查 —— 零 LLM 成本自检（PySocks/代理端口/yfinance/DeepSeek key），最先跑这个
    python scripts/run_baseline.py --preflight --ticker AAPL

    # 0) 冒烟测试 —— 1 只票 1 个日期，确认 LLM/网络/key 都通（最便宜，先跑这个）
    python scripts/run_baseline.py --smoke --ticker AAPL --date 2026-03-15

    # 1) 基线回测 —— 现状系统（LLM 决策，简单仓位），出基线报告
    python scripts/run_baseline.py --baseline --tickers AAPL NVDA

    # 2) 完整 A/B —— 基线 vs 风控增强，跑闸门判定，出报告+仪表盘
    python scripts/run_baseline.py --full --tickers AAPL NVDA --runs 2

参数说明：
    --tickers      代码列表，默认 AAPL NVDA（仅支持美股与加密货币）
    --date         冒烟测试的单个日期 YYYY-MM-DD
    --start/--end  回测区间，默认 end=今天-60天，start=end-180天
    --step         再平衡间隔交易日，默认 10（约两周）
    --holding-days 持仓天数，默认 5
    --runs         每只票跑几次取分布（LLM 非确定性），默认 2
    --rebalance    跑风控的再平衡日期数，默认 6（控制成本）
    --cost-bps     单边交易成本 bp，默认 5
    --out          输出目录，默认 ./backtest_output

注意：每个 propagate = 一次完整 LLM 图（4分析师+辩论+交易员+风控辩论+PM），
成本随 (tickers × 日期数 × runs) 线性增长。先用 --preflight 自检（零 LLM 成本），
全绿再 --smoke 验证，最后逐步放大。
"""

from __future__ import annotations

import argparse
import queue
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

# Allow running as `python scripts/run_baseline.py` without an editable install, and
# make scripts/_bootstrap importable under importlib-based test loading too
# (spec_from_file_location does not put scripts/ on sys.path).
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _bootstrap  # noqa: E402

_bootstrap.bootstrap()  # project-root sys.path + UTF-8 console (Windows GBK)

from yialpha.logging_config import setup_logging  # noqa: E402

setup_logging()

import pandas as pd  # noqa: E402

from yialpha.backtest.cache import DecisionCache  # noqa: E402
from yialpha.backtest.engine import run_backtest  # noqa: E402
from yialpha.backtest.report import write_report  # noqa: E402
from yialpha.backtest.validation_gate import evaluate_gate  # noqa: E402
from yialpha.dataflows.config import submit_with_context  # noqa: E402
from yialpha.dataflows.symbol_utils import (  # noqa: E402
    UnsupportedMarketError,
    require_supported_market,
)
from yialpha.default_config import DEFAULT_CONFIG  # noqa: E402
from yialpha.graph.trading_graph import YiAlphaGraph  # noqa: E402
from yialpha.monitoring.dashboard import write_dashboard  # noqa: E402
from yialpha.risk.manager import RiskManager, build_backtest_weight_fn  # noqa: E402


def _rebalance_dates(start: str, end: str, step: int, n: int) -> list[str]:
    """从 [start,end] 里均匀抽 n 个交易日，间隔约 step 个交易日。"""
    if step < 1:
        raise SystemExit(
            f"--step must be >= 1 (got {step}); step 0 would repeat the "
            f"same rebalance date {n} times"
        )
    idx = pd.bdate_range(start, end)
    if len(idx) < n:
        # Round-17: this branch returned every business day in the window
        # (consecutive days, no longer `step` apart) with no word -- the same
        # shrunken calendar round-10 made the branch below announce.
        picked = list(idx)
    else:
        # 从末尾往前抽，保证有足够的"未来"价格做持仓 mark
        picked = [idx[-1 - step * i] for i in range(n) if i * step < len(idx)]
        picked.reverse()
    # Round-10: a narrow --start/--end window with a large step silently
    # yielded FEWER than n dates (i*step >= len(idx) dropped picks) — the
    # backtest ran on a shrunken calendar with no signal to the operator.
    if len(picked) < n:
        print(
            f"⚠ rebalance calendar shrunk: requested {n} dates ~{step} "
            f"business days apart over {start}..{end} "
            f"({len(idx)} business days) but only {len(picked)} fit; "
            f"widening the window or lowering --step/--rebalance",
            file=sys.stderr, flush=True,
        )
    return [d.strftime("%Y-%m-%d") for d in picked]


def _build_graph(
    debug: bool = False,
    risk_enabled: bool | None = None,
    node_perf_telemetry: bool = False,
    asset_type: str = "stock",
    tickers: tuple | list = (),
) -> YiAlphaGraph:
    config = DEFAULT_CONFIG.copy()
    # Validation runs must not depend on persistent lessons written by an
    # earlier ticker/run ordering. Point-in-time filtering prevents lookahead,
    # but a shared memory log would still make repeated A/B samples stateful.
    config["memory_enabled"] = False
    # Let each mode control the quantitative overlay explicitly instead of
    # inheriting the DEFAULT_CONFIG flip (baseline forces it off, full on);
    # None inherits the default (currently on -- the full analysis path).
    if risk_enabled is not None:
        config["risk_enabled"] = risk_enabled
    # T0: opt-in node-level perf telemetry (off by default = byte-identical).
    # `--profile` flips it on for a 1-ticker smoke so we get a node → wall-time
    # breakdown without changing any agent's input/depth.
    if node_perf_telemetry:
        config["node_perf_telemetry"] = True
    # Round-11 C1: route the analyst set through the single-source batch
    # filter so the crypto fundamentals drop AND the positioning_split
    # flag-on append reach the backtest graphs too (this builder used to
    # hand the bare 4-analyst default, silently excluding the Positioning
    # analyst from --full). Stock runs (and flag-off runs of any class)
    # return the input unchanged — byte-equivalent graph.
    selected_analysts: tuple = ("market", "social", "news", "fundamentals")
    if tickers:
        from yialpha.batch.runner import batch_selected_analysts

        selected_analysts = batch_selected_analysts(asset_type, tickers)
    return YiAlphaGraph(
        selected_analysts=selected_analysts, debug=debug, config=config,
    )


def _map_tickers(
    tickers, task, workers: int = 1, risk_enabled: bool | None = None,
    asset_type: str = "stock",
):
    """Run ``task(ticker, graph) -> result`` for each ticker; concurrent across tickers.

    Each ticker borrows ONE graph instance from a pool of K (one graph per worker).
    ``propagate`` mutates instance state (self.ticker / self.curr_state / self.graph
    recompile), so a single shared graph cannot serve concurrent tickers — hence the
    pool, never shared across threads. Within a ticker, dates/runs stay serial (the
    task body loops them). ``workers`` <= 1 takes a strict serial path with one graph
    and is byte-equivalent to the previous single-``ta`` loop. Results come back in
    input ticker order.

    ``risk_enabled`` is threaded into every built graph so each mode controls the
    quantitative overlay explicitly instead of inheriting the DEFAULT_CONFIG flip
    (baseline forces it off, full forces it on); ``None`` inherits the default.
    """
    # Round-17: the pool path keys its results by ticker, so a ticker named
    # twice ran twice (two backtests racing on that ticker's state logs and
    # cache) and handed back the second result twice while the first was
    # discarded; the serial path returned two distinct results. Run every
    # ticker once, the way ``BatchRunner._dedup`` does, and say what was dropped.
    seen: set[str] = set()
    dropped: list[str] = []
    unique: list = []
    for t in tickers:
        key = t.strip().upper()
        if key in seen:
            dropped.append(t)
        else:
            seen.add(key)
            unique.append(t)
    if dropped:
        print(
            f"⚠ removed {len(dropped)} duplicate ticker(s) from the batch: {dropped} "
            f"(each ticker is run once)",
            file=sys.stderr, flush=True,
        )
    tickers = unique

    if workers <= 1:
        graph = _build_graph(
            debug=False, risk_enabled=risk_enabled,
            asset_type=asset_type, tickers=tickers,
        )
        # Isolate per-ticker failures: one bad ticker (yfinance 404, a single
        # propagate error, ...) must not abort the whole batch and discard the
        # other tickers' already-computed results. A failed ticker becomes a
        # None placeholder in input order; callers skip None entries.
        out: list = []
        for t in tickers:
            try:
                out.append(task(t, graph))
            except Exception as exc:  # noqa: BLE001 -- isolate per-ticker failure
                print(f"[{t}] ❌ ticker failed, skipping: {exc!r}",
                      file=sys.stderr, flush=True)
                out.append(None)
        return out

    pool: queue.Queue = queue.Queue()
    for _ in range(workers):
        pool.put(_build_graph(
            debug=False, risk_enabled=risk_enabled,
            asset_type=asset_type, tickers=tickers,
        ))

    results: dict = {}

    def run(t):
        graph = pool.get()
        try:
            return task(t, graph)
        finally:
            pool.put(graph)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        future_to_ticker = {submit_with_context(ex, run, t): t for t in tickers}
        for fut in as_completed(future_to_ticker):
            t = future_to_ticker[fut]
            try:
                results[t] = fut.result()
            except Exception as exc:  # noqa: BLE001 -- isolate per-ticker failure
                # Same isolation as the serial path: a raised task here would
                # otherwise exit the loop, drop every other ticker's result in
                # shutdown(wait=True), and crash baseline_backtest/full_ab.
                print(f"[{t}] ❌ ticker failed, skipping: {exc!r}",
                      file=sys.stderr, flush=True)
                results[t] = None
    return [results.get(t) for t in tickers]


def preflight(ticker: str) -> int:
    """档 -1：零/近零成本自检——确认 smoke 能跑通（不构造 graph、不调 LLM 图）。

    6 项检查：依赖(含 PySocks) / env+key / 代理端口 / yfinance 实拉 / yfinance 新闻探活 /
    DeepSeek 探活。
    DeepSeek 用免费 GET /v1/models（非 chat completion），走 NO_PROXY 直连，零 LLM 成本。

    检查逻辑由 yialpha.monitoring.preflight.run_health 单一实现（web 健康页
    用同一份）；本函数只负责把结构化结果渲染成中文 stdout。
    """
    from yialpha.monitoring.preflight import run_health

    print(f"\n=== 起飞检查（preflight）：{ticker} ===")
    report = run_health(ticker)
    for c in report["checks"]:
        line = f"  {'✅' if c['ok'] else '❌'} {c['name']}"
        if not c["ok"] and c.get("hint"):
            line += f"  → {c['hint']}"
        print(line)

    ok = report["ok"]
    verdict = "✅ 全部通过，可以跑 --smoke" if ok else "❌ 有未通过项，先修上面 ❌ 再跑 --smoke"
    print(f"\n  → {verdict}")
    return 0 if ok else 2


def _print_perf_table(tracker) -> None:
    """打印「节点 → 墙钟占比 + token」表（--profile 用）。

    纯观测：读 tracker.serialize()，不改任何 agent 行为。节点按墙钟降序，
    末行汇总。token 列反映该节点触发的 LLM 调用（active-node 归因）。
    """
    data = tracker.serialize()
    nodes = data.get("nodes", {})
    if not nodes:
        print("  (perf: 无节点耗时数据)")
        return
    total = data["totals"]["wall_seconds"] or 0.0
    rows = sorted(nodes.items(), key=lambda kv: kv[1]["wall_seconds"], reverse=True)
    print("\n=== 节点墙钟占比（--profile，仅观测） ===")
    print(f"  {'node':28s} {'wall(s)':>9s} {'%':>6s} {'calls':>6s} "
          f"{'tok_in':>9s} {'tok_out':>9s} {'tok_reason':>11s}")
    for name, s in rows:
        pct = (s["wall_seconds"] / total * 100.0) if total else 0.0
        print(f"  {name:28s} {s['wall_seconds']:9.2f} {pct:5.1f}% {s['calls']:6d} "
              f"{s['tokens_in']:9d} {s['tokens_out']:9d} {s['tokens_reasoning']:11d}")
    t = data["totals"]
    print(f"  {'TOTAL':28s} {total:9.2f}             "
          f"{t['tokens_in']:9d} {t['tokens_out']:9d} {t['tokens_reasoning']:11d}")


def smoke(ticker: str, date: str, profile: bool = False, asset_type: str = "stock") -> int:
    """档 0：跑一次 propagate，确认链路通。

    ``profile`` 开启节点级耗时遥测（零影响：只观测，不改 agent 输入/深度），
    propagate 后打印「节点→墙钟占比」表，定位真实瓶颈。``asset_type``
    threads through to propagate — the perp smoke route
    (``--smoke --asset-type crypto_perp``) is the documented way to verify
    the perp pipeline, and it used to silently run the stock pipeline
    against a perp symbol (propagate's default) while the assembled
    perp_kwargs sat unused: exactly the wrong-venue analysis the flag
    exists to prevent.
    """
    print(
        f"\n=== 冒烟测试：{ticker} @ {date}"
        f"{(' + --profile') if profile else ''} [{asset_type}] ==="
    )
    try:
        ta = _build_graph(
            debug=False, node_perf_telemetry=profile,
            asset_type=asset_type, tickers=(ticker,),
        )
        final_state, rating = ta.propagate(ticker, date, asset_type=asset_type)
        print(f"评级: {rating}")
        decision = (final_state or {}).get("final_trade_decision", "")
        print(f"决策摘要（前 400 字）:\n{(decision or '')[:400]}")
        if profile and ta.perf_tracker is not None:
            _print_perf_table(ta.perf_tracker)
        print("\n✅ 链路打通，LLM/网络/key 都正常。可以进 --baseline。")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"\n❌ 冒烟失败：{exc}", file=sys.stderr)
        print("排查：1) 代理是否通  2) DEEPSEEK_API_KEY 是否有效  "
              "3) yfinance 能否拉到该票该日数据", file=sys.stderr)
        return 2


def baseline_backtest(tickers, start, end, step, n_dates, holding_days, cost_bps, runs, out,
                      workers=1, asset_type="stock", perp_kwargs=None):
    """档 1：纯基线回测（无风控 overlay）。

    ``workers`` > 1 并发跑多个 ticker（每票借一个独立 graph 实例，内部
    dates/runs 仍串行）。默认 ``workers``=1 与今天逐票串行完全等价。
    ``asset_type="crypto_perp"`` 时引擎自动改用 Binance perp 自身 K 线计价、
    拉取资金费，并可叠加 ``perp_kwargs``（杠杆/做空/费用模型）。
    """
    perp_kwargs = perp_kwargs or {}
    print(f"\n=== 基线回测：{tickers} | {start}→{end} | {n_dates}×再平衡 ×{runs} 次 ===")
    dates = _rebalance_dates(start, end, step, n_dates)
    print(f"  再平衡日期 {dates}")

    def per_ticker(t, ta):
        out_res = []
        for r in range(runs):
            print(f"    [{t}] run {r} ...", flush=True)
            res = run_backtest(ta, t, dates, holding_days=holding_days,
                               cost_bps=cost_bps, run_tag=f"base_r{r}",
                               factor_model="3", asset_type=asset_type,
                               **perp_kwargs)
            m = res.metrics
            print(f"      [{t}] 总收益 {m.total_return:.2%} | Sharpe {m.sharpe:.2f} | "
                  f"MDD {m.max_drawdown:.2%} | vs B&H alpha (ann.) {m.alpha_vs_buyhold:.2%}")
            out_res.append(res)
        return out_res

    # Pure baseline: force the quantitative overlay OFF at the graph layer so
    # this mode stays the clean Phase-0 reference regardless of the default.
    nested = _map_tickers(
        tickers, per_ticker, workers, risk_enabled=False,
        asset_type=asset_type,
    )
    # _map_tickers yields None for any ticker whose task raised; skip those so
    # one failure does not crash the report step.
    all_results = [r for sub in nested if sub for r in sub]
    failures = sum(1 for sub in nested if sub is None)
    if not all_results:
        print("\n❌ 基线回测：所有 ticker 均失败，无报告可写。", file=sys.stderr)
        return False
    path = write_report(all_results, results_dir=out)
    write_dashboard(all_results, results_dir=out)
    print(f"\n📊 基线报告: {path}")
    print(f"📊 仪表盘(用浏览器打开): {Path(out) / 'monitoring' / 'dashboard.html'}")
    if failures:
        print(f"⚠️ {failures}/{len(nested)} ticker 失败（已跳过，不影响其余报告）。",
              file=sys.stderr)
    # Return ok so main() can exit non-zero when any ticker failed (CI signal).
    return failures == 0


def _safe_filename_component(ticker: str) -> str:
    """Ticker → legal filename component.

    Same rule as yialpha/backtest/report.py:405-407 (``write_report``'s
    ``safe`` local): keep alnum + ``.`` ``_`` ``-``, everything else → ``_``.
    Round-13: ``gate_{t}.md`` interpolated the RAW ticker — ``BTC:USDT``
    (colon: reserved on Windows) or ``a/b`` (path separator → nested dir)
    raised OSError only at the report step, i.e. AFTER the full LLM spend of
    the whole full_ab run. Sanitizing here mirrors the backtest report's
    own defense instead of duplicating a different one.
    """
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in ticker)


def full_ab(tickers, start, end, step, n_dates, holding_days, cost_bps, runs, out, workers=1,
            asset_type="stock", perp_kwargs=None):
    """档 2：基线 vs 风控增强 + 闸门判定。

    ``workers`` > 1 并发跑多个 ticker（每票借独立 graph 实例）。默认 ``workers``=1
    与今天逐票串行等价；闸门判定与报告聚合始终串行（确定性顺序）。
    ``asset_type``/``perp_kwargs`` 语义与 baseline_backtest 相同，两腿同等应用。
    """
    perp_kwargs = perp_kwargs or {}
    print(f"\n=== 完整 A/B：基线 vs Phase-1 风控 | {tickers} ===")

    # 启用风控配置
    risk_cfg = DEFAULT_CONFIG.copy()
    risk_cfg["risk_enabled"] = True
    dates = _rebalance_dates(start, end, step, n_dates)
    print(f"  再平衡日期 {dates}")

    # DSR multiple-testing deflation: n_trials = number of DISTINCT strategy
    # configurations compared in this A/B and from which the gate selects.
    # Here that is 2 (baseline rating→weight vs risk-overlay weight_fn). The
    # `runs` loop below re-realizes the SAME risk config under LLM
    # non-determinism -- those are repeated measurements, not independent
    # strategies, so they do not inflate the trial count. With n_trials=1
    # (the prior hard-coded value) the DSR hurdle collapses to 0 and any
    # positive Sharpe trivially "clears" it, making the live-go/no-go gate
    # (evaluate_gate below) nearly vacuous. n_trials=2 makes the hurdle real.
    n_trials = 2

    def per_ticker(t, ta):
        print(f"\n  [{t}] 开始", flush=True)
        baselines = []
        improved = []
        for r in range(runs):
            # Materialize one LLM decision tape, then replay that exact tape in
            # the risk-sized leg. A fresh manager/adapter per pair prevents the
            # drawdown breaker, Kelly ledger and closure state leaking across
            # runs or tickers.
            pair_tag = f"ab_pair_{t}_r{r}"
            base = run_backtest(
                ta, t, dates, holding_days=holding_days,
                cost_bps=cost_bps, run_tag=pair_tag, cache=decision_cache,
                n_trials=n_trials, factor_model="3",
                asset_type=asset_type, **perp_kwargs,
            )
            rm = RiskManager.from_config(risk_cfg)
            wfn = build_backtest_weight_fn(rm, t)
            res = run_backtest(
                ta, t, dates, holding_days=holding_days,
                cost_bps=cost_bps, weight_fn=wfn,
                run_tag=pair_tag, cache=decision_cache,
                n_trials=n_trials, factor_model="3",
                asset_type=asset_type, **perp_kwargs,
            )
            mb = base.metrics
            mi = res.metrics
            print(f"    [{t}] 配对 run{r} 基线: 总收益 {mb.total_return:.2%} | "
                  f"Sharpe {mb.sharpe:.2f} | MDD {mb.max_drawdown:.2%}")
            print(f"    [{t}] 风控 run{r}: 总收益 {mi.total_return:.2%} | Sharpe {mi.sharpe:.2f} | "
                  f"MDD {mi.max_drawdown:.2%} | DSR {mi.deflated_sharpe:.2f}")
            baselines.append(base)
            improved.append(res)
        return (t, baselines, improved)

    # Keep graph-level risk off for both legs; otherwise the baseline is already
    # risk-adjusted and the improved leg applies a second overlay. The cache is
    # temporary to this invocation: it pairs A/B decisions without silently
    # reusing an older experiment's LLM outputs.
    with tempfile.TemporaryDirectory(prefix="yialpha_ab_decisions_") as cache_dir:
        decision_cache = DecisionCache(cache_dir, enabled=True)
        gate_inputs = _map_tickers(
            tickers, per_ticker, workers, risk_enabled=False,
            asset_type=asset_type,
        )

    # 每只票独立判定闸门（串行，确定性顺序）。_map_tickers 对失败的 ticker
    # 返回 None 占位 —— 跳过它（无 base/improved 可判定），并计入整体失败。
    all_render = []
    all_pass = True
    for gi in gate_inputs:
        if gi is None:
            all_pass = False
            continue
        t, baselines, improved = gi
        verdict = evaluate_gate(baselines, improved)
        md = verdict.render()
        print(f"\n  [{t}] 闸门判定: {'✅ PASS' if verdict.passes else '❌ FAIL'} "
              f"| DSR {verdict.mean_dsr:.2f} | 跑赢B&H {verdict.beats_buyhold}")
        print(f"    建议: {verdict.recommendation[:160]}...")
        Path(out).mkdir(parents=True, exist_ok=True)
        # Round-13: sanitize the ticker before it hits the filesystem (see
        # _safe_filename_component) — the write is the LAST step of full_ab,
        # after the entire LLM spend.
        (Path(out) / f"gate_{_safe_filename_component(t)}.md").write_text(
            md, encoding="utf-8"
        )
        all_render += baselines + improved
        if not verdict.passes:
            all_pass = False

    if all_render:
        write_report(all_render, results_dir=out)
    write_dashboard([gi[1][0] for gi in gate_inputs if gi is not None and gi[1]],
                    results_dir=out, kill_switch=False)
    print(f"\n📊 报告/仪表盘/闸门判定 都写到: {out}")
    # CLAUDE.md: 「闸门 PASS 才做券商适配」—— return the aggregated verdict so
    # main() exits non-zero on any FAIL (or any ticker failure), for CI gating.
    return all_pass


def main():
    p = argparse.ArgumentParser(description="YiAlpha 一键回测")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="起飞检查：零成本自检（最先跑这个）")
    mode.add_argument("--smoke", action="store_true", help="冒烟：1票1日")
    mode.add_argument("--baseline", action="store_true", help="基线回测")
    mode.add_argument("--full", action="store_true", help="基线 vs 风控 A/B + 闸门")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "NVDA"])
    p.add_argument("--ticker", default="AAPL", help="冒烟用单只")
    p.add_argument("--date", default="2026-03-15", help="冒烟日期")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--step", type=int, default=10)
    p.add_argument("--rebalance", type=int, default=6, help="再平衡次数")
    p.add_argument("--holding-days", type=int, default=5)
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--asset-type", default="stock",
                   choices=["stock", "crypto", "crypto_spot", "crypto_perp"],
                   help="crypto_perp：Binance 永续自身 K 线计价 + 资金费拖累（覆盖缺口 fail-closed）；"
                        "crypto_spot 亦可冒烟/回测（现货轨道）")
    p.add_argument("--leverage", type=float, default=1.0,
                   help="永续杠杆（>1 启用 isolated 保证金/强平建模；仅 crypto_perp）")
    p.add_argument("--allow-short", action="store_true",
                   help="永续做空（Sell→-1x，收资金费；仅 crypto_perp）")
    p.add_argument("--slippage-bps", type=float, default=0.0,
                   help="成交滑点 bps（不利方向折入成交价）")
    p.add_argument("--bnb-discount", action="store_true",
                   help="手续费按 BNB 抵扣 9 折")
    p.add_argument("--no-simulate-stops", action="store_true",
                   help="关闭止损触发模拟（默认 crypto_perp 开启：overlay 止损按 GTC "
                        "stop-market 在 bar 极值触发成交；关闭后止损仅是建议元数据）")
    p.add_argument("--liq-price-type", default="mark", choices=["mark", "last"],
                   help="强平触发价格口径（默认 mark：币安按 mark price 强平，K 线计价仍用 "
                        "last；last 恢复单序列行为；仅 leverage>1 时生效）")
    p.add_argument("--workers", type=int, default=1,
                   help="跨 ticker 并发数 K（1=串行，与今天等价；>1 并发，受 DeepSeek RPM/代理约束）")
    p.add_argument("--profile", action="store_true",
                   help="（配合 --smoke）开启节点级耗时遥测，propagate 后打印 节点→墙钟占比 表（零影响，仅观测）")
    p.add_argument("--out", default="backtest_output")
    args = p.parse_args()
    # Round-10: --runs 0 used to escape as a bare ValueError from
    # evaluate_gate (or, on the baseline path, as a contradictory
    # "all tickers failed" summary with failures=0); --rebalance 0 hit the
    # step-0 repeat guard in _rebalance_dates only after the graph was
    # built. Fail fast with a clean usage error instead.
    if args.runs < 1:
        p.error(f"--runs must be >= 1 (got {args.runs})")
    if args.rebalance < 1:
        p.error(f"--rebalance must be >= 1 (got {args.rebalance})")
    if args.holding_days < 1:
        p.error(f"--holding-days must be >= 1 (got {args.holding_days})")
    if args.workers < 1:
        p.error(f"--workers must be >= 1 (got {args.workers})")
    # Round-17: --smoke handed --date to the graph untouched. The graph does
    # not validate it either, so an impossible date paid for the analysts
    # before the data-vacuum gate stopped the run, and a non-canonical one
    # wrote full_states_log_<as typed>.json where the web store and
    # verify-history never look (round-13 closed the same hole in the batch
    # entry). Same predicate as run_robust --date and the web endpoint.
    if args.smoke:
        from yialpha.cli.utils import is_canonical_ymd

        if not is_canonical_ymd(args.date):
            p.error(f"--date must be YYYY-MM-DD (got {args.date!r})")

    # Market gate（本脚本绕过 prepare_batch_run 的 CLI 闸门）：仅支持美股 +
    # 加密货币，入口处逐个校验 --tickers，命名违规 ticker 后立刻退出——
    # 不让非美股符号在图跑到一半才死在 vendor 调用里。
    for t in args.tickers:
        try:
            require_supported_market(t)
        except UnsupportedMarketError as exc:
            sys.exit(
                f"✗ --tickers 含不支持的市场的标的 {t!r}（仅支持美股与加密"
                f"货币，如 AAPL / BTCUSDT）: {exc}"
            )

    end = args.end or (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
    start = args.start or (datetime.strptime(end, "%Y-%m-%d")
                           - timedelta(days=180)).strftime("%Y-%m-%d")

    # Perp knobs thread through both modes; at defaults the dict is empty and
    # every call is byte-identical to the pre-perp behaviour.
    perp_kwargs = {}
    if args.asset_type == "crypto_perp":
        if args.leverage != 1.0:
            perp_kwargs["leverage"] = args.leverage
        if args.allow_short:
            perp_kwargs["allow_short"] = True
        if args.slippage_bps:
            perp_kwargs["slippage_bps"] = args.slippage_bps
        if args.bnb_discount:
            perp_kwargs["bnb_discount"] = True
        if args.no_simulate_stops:
            perp_kwargs["simulate_stop_triggers"] = False
        if args.liq_price_type != "mark":
            perp_kwargs["liquidation_price_type"] = args.liq_price_type
        print(f"  perp 模式: leverage={args.leverage} short={args.allow_short} "
              f"slippage={args.slippage_bps}bps bnb9折={args.bnb_discount} "
              f"止损模拟={'关' if args.no_simulate_stops else '开'} "
              f"强平口径={args.liq_price_type}")

    if args.preflight:
        if args.asset_type != "stock":
            print(
                f"⚠ --preflight 不区分 asset-type（{args.asset_type} 仅对 "
                "--smoke/--baseline/--full 生效）",
                file=sys.stderr,
            )
        sys.exit(preflight(args.ticker))
    elif args.smoke:
        sys.exit(
            smoke(args.ticker, args.date, profile=args.profile,
                  asset_type=args.asset_type)
        )
    elif args.baseline:
        ok = baseline_backtest(args.tickers, start, end, args.step, args.rebalance,
                               args.holding_days, args.cost_bps, args.runs, args.out,
                               workers=args.workers, asset_type=args.asset_type,
                               perp_kwargs=perp_kwargs)
        sys.exit(0 if ok else 1)
    else:
        ok = full_ab(args.tickers, start, end, args.step, args.rebalance,
                     args.holding_days, args.cost_bps, args.runs, args.out,
                     workers=args.workers, asset_type=args.asset_type,
                     perp_kwargs=perp_kwargs)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
