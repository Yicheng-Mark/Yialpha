"""多日窗口决策序列 + 量化风控叠加层。

对一只票在多个交易日各跑一次完整 propagate（每日独立 graph，无跨日记忆），
全程开 risk_enabled，传一个固定 $100k 全现金假设组合，让 Kelly/ATR/CVaR 层
在每日评级+ATR 下给出目标仓位/止损/regime，观察随行情下跌的演化。

用法：
  python scripts/analyze_window.py --ticker NVDA \
      --dates 2026-05-14 2026-05-29 2026-06-10 2026-06-18 2026-06-26 \
      --equity 100000 --risk --out analysis_output

  Binance USDT-M 永续合约（NVDAUSDT 一类）必须带 --asset-type crypto_perp：
  python scripts/analyze_window.py --ticker NVDAUSDT --asset-type crypto_perp \
      --dates 2026-05-14 2026-05-29 --out analysis_output
"""
import argparse
import json
import re
import sys
from pathlib import Path

# Allow running as `python scripts/analyze_window.py` without an editable install, and
# make scripts/_bootstrap importable under importlib-based test loading too
# (spec_from_file_location does not put scripts/ on sys.path).
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _bootstrap  # noqa: E402

_bootstrap.bootstrap()  # project-root sys.path + UTF-8 console (Windows GBK)

# noqa: E402 — imports sit after the bootstrap shim above (project-root
# sys.path + Windows GBK UTF-8 reconfigure; the except branches below print
# ❌ — without it a UnicodeEncodeError would mask the real exception).
from yialpha.cli.utils import is_canonical_ymd  # noqa: E402
from yialpha.default_config import DEFAULT_CONFIG  # noqa: E402
from yialpha.graph.overlay_fields import parse_overlay  # noqa: E402
from yialpha.graph.trading_graph import YiAlphaGraph  # noqa: E402


def run_one(
    ticker: str, date: str, equity: float, risk: bool, asset_type: str = "stock",
) -> dict:
    cfg = DEFAULT_CONFIG.copy()
    cfg["risk_enabled"] = risk
    ta = YiAlphaGraph(debug=False, config=cfg)
    portfolio_state = {"cash": equity, "equity": equity, "positions": {},
                       "sectors": {}, "returns_history": [], "trade_history": []}
    final_state, rating = ta.propagate(
        ticker, date, asset_type=asset_type, portfolio_state=portfolio_state,
    )
    decision = (final_state or {}).get("final_trade_decision", "")
    overlay = parse_overlay(decision) or {}
    return {
        "date": date, "rating": rating,
        "price": overlay.get("entry"),
        "overlay": overlay,
        "decision_excerpt": decision[:1200],
        "full_decision": decision,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="YiAlpha 多日窗口 + 风控序列")
    p.add_argument("--ticker", default="NVDA")
    p.add_argument("--dates", nargs="+", default=[
        "2026-05-14", "2026-05-29", "2026-06-10", "2026-06-18", "2026-06-26"])
    p.add_argument("--equity", type=float, default=100000.0)
    p.add_argument("--risk", action="store_true", default=True)
    p.add_argument("--no-risk", dest="risk", action="store_false")
    # 显式指定、不做 auto：auto 会把 NVDAUSDT 这类永续合约判成 Yahoo 现货去跑
    # （同 run_robust 的资产类型陷阱），本脚本只跑一只票，要求写明轨道。
    p.add_argument(
        "--asset-type", choices=["stock", "crypto", "crypto_spot", "crypto_perp"],
        default="stock",
        help="分析轨道，默认 stock；Binance USDT-M 永续合约（NVDAUSDT 一类）给 crypto_perp，"
             "Binance 现货给 crypto_spot",
    )
    p.add_argument("--out", default="analysis_output")
    args = p.parse_args()

    # Round-13 [P3]：ticker 原样内插输出文件名（f"window_{ticker}.json"）
    # ——同 ic_dataset 的白名单校验；--dates 每个值用 is_canonical_ymd
    # （yialpha.cli.utils，与 run_robust --date 同一口径）。非法 exit 2，
    # 不带无效参数跑多日 propagate。
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.ticker):
        print(f"❌ --ticker 含输出文件名不允许的字符（白名单 [A-Za-z0-9._-]）："
              f"{args.ticker!r}", file=sys.stderr)
        return 2
    bad_dates = [d for d in args.dates if not is_canonical_ymd(d)]
    if bad_dates:
        print(f"❌ --dates 每项必须是补零的 YYYY-MM-DD（got {bad_dates!r}）",
              file=sys.stderr)
        return 2

    print(f"\n=== 窗口序列：{args.ticker}  asset_type={args.asset_type}  "
          f"risk_enabled={args.risk}  equity=${args.equity:,.0f} ===",
          flush=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"window_{args.ticker}.json"
    # 增量落盘：每跑完一天就写一次，最后一天卡住也不丢前面的成果
    rows = []
    for i, date in enumerate(args.dates, 1):
        print(f"\n--- [{i}/{len(args.dates)}] {args.ticker} @ {date} 开始 ---", flush=True)
        try:
            rec = run_one(
                args.ticker, date, args.equity, args.risk, asset_type=args.asset_type,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"❌ {date} 失败：{exc}", file=sys.stderr, flush=True)
            rec = {"date": date, "rating": "ERROR", "overlay": {}, "decision_excerpt": str(exc)}
        ov = rec.get("overlay", {})
        print(f"   评级={rec['rating']}  价={ov.get('entry','-')}  "
              f"动作={ov.get('action','-')}  目标仓位={ov.get('target_weight','-')}  "
              f"止损={ov.get('stop_loss','-')}  regime={ov.get('regime','-')}", flush=True)
        rows.append(rec)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   [增量落盘] 已写入第 {i} 天 → {path}", flush=True)

    # Round-10: exit code must reflect failures — every day erroring used to
    # still exit 0 (batch drivers treat this script's rc as the verdict).
    failures = sum(1 for r in rows if r.get("rating") == "ERROR")
    if failures:
        print(
            f"\n⚠ {failures}/{len(rows)} 天失败（rating=ERROR，详见 dump）：{path}",
            file=sys.stderr, flush=True,
        )
        return 1
    print(f"\n全部完成，dump：{path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
