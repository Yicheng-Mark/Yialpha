#!/usr/bin/env python
"""
trade_ticket.py — YiAlpha 分析完成后的「交执行单」生成器。

只读取已生成的报告产物（~/.yialpha/logs/reports/<TICKER>_<ts>/），不触碰任何
agent / 图 / 数据流，零影响（符合「增强层零影响」铁律）。给定用户资金 + 风险偏好，
依据固定分数法（risk-of-ruin）+ ATR 止损 + R 倍数止盈 + 爆仓安全杠杆，输出一张
可执行的交易单：方向 / 入场 / 止损 / 止盈 / 仓位 / 杠杆 / 保证金 / 爆仓价。

用法：
    python scripts/trade_ticket.py                       # 自动取最新报告
    python scripts/trade_ticket.py --ticker BTCUSDT      # 取该 ticker 最新报告
    python scripts/trade_ticket.py --report-dir <path>   # 指定报告目录
    python scripts/trade_ticket.py --capital 10000       # 资金（必填，或交互询问）
    python scripts/trade_ticket.py --capital 10000 --risk-profile moderate
    python scripts/trade_ticket.py --capital 10000 --json

风险偏好：conservative(单笔风险 1.0%) / moderate(1.5%, 默认) / aggressive(2.5%)

免责声明：本脚本为研究框架的后处理工具，输出基于历史回测公式与 LLM 推理结论，不构成
任何投资建议。杠杆交易有爆仓归零风险。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

# Windows 控制台是 GBK(cp936)，打印中文/符号会 UnicodeEncodeError —— 共享 bootstrap
# 把两个流都强制成 UTF-8（stderr 同样：✗/中文错误信息也走错误流，单改 stdout 不够）。
# 本脚本自己的目录先进 sys.path（``import _bootstrap`` 用：直接运行时 sys.path[0]
# 就是它，但 spec_from_file_location 加载时不会自动加）；bootstrap 再把**本检出**的
# 项目根插到最前——此前没有这一步，从另一份检出运行时 ``import yialpha`` 静默落到
# 解释器里已安装（editable）的那一份。
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _bootstrap  # noqa: E402

_bootstrap.bootstrap()  # 项目根 sys.path + UTF-8 控制台（Windows GBK）

# ---------------------------------------------------------------------------
# 资产类型 / 方向 / 评级 常量
# ---------------------------------------------------------------------------
# 杠杆/爆仓/止盈核心数学已抽到 yialpha/risk/perp_ticket.py（运行时风险
# overlay 复用同一套公式）；本脚本保留展示用的本地常量与报告解析。

from yialpha.dataflows.binance_brackets import (  # noqa: E402
    DEFAULT_USDT_M_BRACKETS,
    mmr_for_notional,
)
from yialpha.risk.perp_ticket import (  # noqa: E402
    ATR_STOP_MULT,
    LIQ_FEE_RATE_EST,
    LIQ_SAFETY,
    RATING_STRENGTH,
    VOL_K,
    advisory_leverage_cap,
    compute_leverage,
    liquidation_price,
    take_profits,
)

#: 单笔风险预算（占资金比例）
RISK_FRAC = {"conservative": 0.010, "moderate": 0.015, "aggressive": 0.025}

#: 框架的评级→信心映射（仅作透明展示，不直接驱动杠杆；杠杆用方向强度）
RATING_TO_CONFIDENCE = {
    "Buy": 0.90, "Overweight": 0.72, "Hold": 0.55, "Underweight": 0.35, "Sell": 0.12,
}


# ---------------------------------------------------------------------------
# 报告定位
# ---------------------------------------------------------------------------

def _results_dir() -> Path:
    """复用框架的 results_dir 解析（YIALPHA_RESULTS_DIR / ~/.yialpha/logs）。"""
    home = os.path.join(os.path.expanduser("~"), ".yialpha")
    return Path(os.getenv("YIALPHA_RESULTS_DIR", os.path.join(home, "logs"))) / "reports"


def _complete_runs(root: Path) -> list[Path]:
    """``root`` 下带 complete_report.md 的 run 目录，最新的在前。

    「最新」取 complete_report.md 自己的 mtime（run 完成时写入），不是目录的
    mtime——目录里之后写入任何文件都会改动它；打平按目录名定先后。
    rank_signals.latest_for_ticker 用同一个函数，两个脚本不会挑出不同的 run
    （round-17 后续：此前一个看报告文件、一个看目录）。
    """
    runs: list[tuple[float, str, Path]] = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        report = d / "complete_report.md"
        # 跳过没有 complete_report.md 的半截/中断 run（Round-9 S4）——一个
        # 崩溃的较新 run 否则会遮住最后一份完整报告。
        if not report.is_file():
            continue
        try:
            mtime = report.stat().st_mtime
        except OSError:
            continue
        runs.append((mtime, d.name, d))
    runs.sort(key=lambda run: (run[0], run[1]), reverse=True)
    return [run[2] for run in runs]


def find_report(ticker: str | None = None, report_dir: str | None = None) -> Path:
    """定位报告目录。优先 report_dir > 按 ticker 最新 > 全局最新。"""
    if report_dir:
        p = Path(report_dir)
        if not p.is_dir():
            raise FileNotFoundError(f"报告目录不存在: {p}")
        return p

    root = _results_dir()
    if not root.is_dir():
        raise FileNotFoundError(
            f"未找到报告根目录 {root}。用 --report-dir 指定，或先跑一次分析。"
        )

    complete = _complete_runs(root)
    if ticker:
        tk = ticker.upper()
        for d in complete:
            if d.name.upper().startswith(tk + "_") or d.name.upper() == tk:
                return d
        raise FileNotFoundError(f"在 {root} 下未找到 ticker={ticker} 的报告。")
    if not complete:
        raise FileNotFoundError(
            f"{root} 下没有任何完整报告（均缺 complete_report.md，"
            "疑似全部中断；用 --report-dir 显式指定）。"
        )
    return complete[0]


def detect_asset_type(ticker: str) -> str:
    """从 ticker 后缀推断资产类型（与报告 state.asset_type 一致）。

    加密后缀一律先给 ``crypto_perp``（tick 级判别在 build_ticket 里用 overlay
    的永续专属 bullet 修正为 crypto_spot）——报告目录名不带 venue 维度。
    """
    t = ticker.upper()
    if t.endswith("USDT") or t.endswith("USDC") or t.endswith("BUSD"):
        return "crypto_perp"
    return "us_stock"


def _overlay_present(parsed_pm: dict) -> bool:
    """decision.md 里是否解析出了量化风控覆盖层的任一字段。

    判别 crypto_spot 的前提是「覆盖层确实渲染过但没有永续专属 bullet」；
    没有覆盖层的报告（risk_enabled 关 / 旧报告）不能当 spot 的证据——
    维持 perp 默认（杠杆语义由 HARD_CEILING 兜底的历史行为）。
    """
    return any(
        parsed_pm.get(k) is not None
        for k in (
            "ovl_action", "ovl_target_weight", "ovl_stop",
            "ovl_entry_ref", "ovl_drawdown_regime",
        )
    )


# ---------------------------------------------------------------------------
# 报告解析（多源优先级）
# ---------------------------------------------------------------------------

def _fnum(s) -> float | None:
    """从字符串里抠出第一个数字（含千分位/逗号/负号/小数/科学计数法）。"""
    if s is None:
        return None
    s = str(s)
    # 先抓"数字串（允许内嵌逗号）"，再去掉逗号转 float。
    # 用 [\d,]* 兼容 "1,234.56" / "65,000.0" / "65000.0"，且不会因 {1,3} 截断无逗号大数。
    # (?:[eE][-+]?\d+)? 兼容科学计数法：overlay 用 %g 渲染价格，低于 1e-4
    # 时输出 "1.14e-05"（PEPEUSDT 级微价合约的止损/入场），旧字符类在 e 处
    # 截断会把止损解析成 1.14——名义本金/TP/爆仓价全部差 5 个数量级。
    # 第二个分支 ``.\d+``（round-17 后续）：没有前导零的小数 ".5" / "-.5" /
    # ".0050" 原先只读到数字部分（5.0 / 50.0），入场 / 止损 / 目标因此差
    # 10–10000 倍。overlay 自己渲染的数字总写作 "0.5"，只有 LLM 手写的
    # 字段会出现这种写法；代价是 "No.5" 这类文本也会读成 0.5。
    m = re.search(r"-?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def parse_trader(md: str) -> dict:
    """解析 3_trading/trader.md（3 档 Action + Entry/Stop）。"""
    out: dict[str, object] = {"action": None, "entry": None, "stop": None, "sizing": None}

    m = re.search(r"\*\*Action\*\*\s*:\s*(\w+)", md, re.I)
    if m:
        out["action"] = m.group(1).strip().capitalize()

    # FINAL TRANSACTION PROPOSAL: **BUY** 作为 action 的权威兜底
    mfp = re.search(r"FINAL TRANSACTION PROPOSAL:\s*\*\*(\w+)\*\*", md, re.I)
    if mfp and not out["action"]:
        out["action"] = mfp.group(1).strip().capitalize()

    m = re.search(r"\*\*Entry Price\*\*\s*:\s*([^\n]+)", md, re.I)
    out["entry"] = _fnum(m.group(1)) if m else None

    m = re.search(r"\*\*Stop Loss\*\*\s*:\s*([^\n]+)", md, re.I)
    out["stop"] = _fnum(m.group(1)) if m else None

    m = re.search(r"\*\*Position Sizing\*\*\s*:\s*([^\n]+)", md, re.I)
    out["sizing"] = m.group(1).strip() if m else None
    return out


def parse_pm_decision(md: str) -> dict:
    """解析 5_portfolio/decision.md：5 档评级 + 量化风控覆盖层（若存在）。"""
    out: dict[str, object] = {
        "rating": None, "price_target": None,
        # 量化风控覆盖层字段（risk_enabled=True 时追加；ATR 止损 / 爆仓体制 / 目标仓位）
        "ovl_action": None, "ovl_target_weight": None, "ovl_stop": None,
        "ovl_entry_ref": None, "ovl_drawdown_regime": None,
        # 框架的可交易性判定（overlay 票据段的第一条 bullet，见
        # yialpha/tickets.py::render_ticket_lines）：TRADEABLE / NO_TRADE /
        # UNEVALUATED，括号里是原因。
        "ovl_tradeability": None, "ovl_tradeability_reason": None,
    }

    # 评级：**Rating**: X（5 档权威）
    m = re.search(r"\*\*Rating\*\*\s*:\s*:?-?\s*\**\s*(Buy|Overweight|Hold|Underweight|Sell)",
                  md, re.I)
    if m:
        out["rating"] = m.group(1).strip().capitalize()
    # 中文报告：**评级**：买入/增持/持有/减持/卖出
    if not out["rating"]:
        cn = {"买入": "Buy", "增持": "Overweight", "持有": "Hold",
              "减持": "Underweight", "卖出": "Sell"}
        m = re.search(r"\*\*评级\*\*\s*[:：]\s*(买入|增持|持有|减持|卖出)", md)
        if m:
            out["rating"] = cn[m.group(1)]

    m = re.search(r"\*\*Price Target\*\*\s*:\s*([^\n]+)", md, re.I)
    out["price_target"] = _fnum(m.group(1)) if m else None

    # 量化风控覆盖层（追加段，可能在 decision.md 或仅 in final_trade_decision）
    def ovl(field_pat):
        m = re.search(r"\*\*" + field_pat + r"\*\*\s*:\s*([^\n]+)", md, re.I)
        return m.group(1).strip() if m else None

    out["ovl_action"] = ovl("Action")  # enter|add|hold|reduce|exit|blocked
    tw = ovl(r"Target Weight")
    if tw:
        out["ovl_target_weight"] = _fnum(tw)  # 百分比数值
    out["ovl_stop"] = _fnum(ovl(r"Stop Loss")) if ovl(r"Stop Loss") else None
    out["ovl_entry_ref"] = _fnum(ovl(r"Entry Reference")) if ovl(r"Entry Reference") else None
    # 永续专属 bullet：overlay 只在 crypto_perp 运行渲染建议杠杆/爆仓价，
    # 现货 overlay 没有——这是现货报告拿到 perp 杠杆建议误诊的判别器。
    out["ovl_is_perp"] = (
        ovl(r"Suggested Leverage") is not None
        or ovl(r"Est\. Liquidation Price") is not None
    )
    dr = ovl(r"Drawdown Regime")
    if dr:
        mm = re.search(r"(normal|caution|no_new|hard_stop)", dr, re.I)
        out["ovl_drawdown_regime"] = mm.group(1).lower() if mm else None
    tv = ovl("Tradeability")
    if tv:
        mm = re.match(r"\s*(TRADEABLE|NO_TRADE|UNEVALUATED)\b\s*(?:\(([^)]*)\))?", tv, re.I)
        if mm:
            out["ovl_tradeability"] = mm.group(1).upper()
            out["ovl_tradeability_reason"] = (mm.group(2) or "").strip() or None
    return out


# NO_TRADE 的原因（yialpha/risk/tradeability.py 的 REASON_* 稳定字符串）。
NO_TRADE_REASON_CN = {
    "hold_rating_no_directional_trade": "Hold 评级没有方向性交易",
    "data_invalid_run_refused": "数据无效，运行已被拒绝",
    "critical_data_missing": "关键数据缺失，判定是在缺数据的情况下做出的",
    "no_target_price": "没有目标价，算不出期望边际",
    "invalid_target_price": "目标价无效",
    "no_reference_price": "没有参考价",
    "cost_estimate_not_finite": "成本估计不是有限数",
    "net_edge_at_or_below_zero": "扣除成本后的净边际 ≤ 0，执行没有正期望",
}


# complete_report.md「## Data Quality」段里的核心降级横幅
# （yialpha/reporting.py::_render_data_quality）。
_DEGRADED_RE = re.compile(r"⚠\s*\*\*DEGRADED RUN\*\*:\s*(\d+)\s+core data categor")


def read_run_quality(report_dir: Path) -> dict:
    """这份报告运行时有多少个核心数据类目没拿到可用数据。

    只读 complete_report.md：横幅是写报告时由运行的 ``data_quality`` 块渲染
    出来的，也是人打开报告时看到的那一行。返回 ``{"degraded": bool,
    "core_sentinel_count": int}``；没有报告或没有横幅即 ``0``。
    """
    p = report_dir / "complete_report.md"
    md = p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""
    m = _DEGRADED_RE.search(md)
    core = int(m.group(1)) if m else 0
    return {"degraded": core > 0, "core_sentinel_count": core}


def parse_market(md: str) -> dict:
    """解析 1_analysts/market.md：当前价、ATR、支撑/阻力（尽力提取）。"""
    out: dict[str, object] = {"current_price": None, "atr": None, "supports": [], "resistances": []}
    if not md:
        return out

    # ATR：多种写法 —— "ATR(14): $7.29" / "ATR at $7.29" / "ATR为 7.29"。
    # 左边界用 (?<![A-Za-z])（round-9 S4 + 自审 R2）：裸 ATR 会命中
    # "NATR: 12" 这类拉丁词内子串；\b 则反过来杀掉中文紧贴的「当前ATR：
    # 7.29」（\w 含 CJK，中文与 A 之间无边界）。负向后行只挡拉丁字母，
    # 两侧都保住。
    for pat in [r"(?<![A-Za-z])ATR\(?\d*\)?\s*(?:\(14\))?\s*[:：]\s*\$?\s*([\d,]+\.?\d*)",
                r"(?<![A-Za-z])ATR\s+(?:at|is|为)?\s*\$?\s*([\d,]+\.?\d*)",
                r"14[日天]ATR[^\d]{0,6}([\d,]+\.?\d*)"]:
        m = re.search(pat, md, re.I)
        if m:
            out["atr"] = _fnum(m.group(1))
            break

    # 当前价 / 收盘价
    for pat in [r"(?:当前价|收盘价|最新价|Current Price|Close)\s*[:：]?\s*\$?\s*([\d,]+\.?\d*)",
                r"价格[：:]\s*\$?\s*([\d,]+\.?\d*)"]:
        m = re.search(pat, md, re.I)
        if m:
            out["current_price"] = _fnum(m.group(1))
            break

    # 支撑 / 阻力（中英，取数值；best-effort，失败不致命）
    supports: list[float] = []
    resistances: list[float] = []
    for m in re.finditer(r"(?:支撑|Support)[^$\d]{0,12}\$?\s*([\d,]+\.?\d*)", md, re.I):
        v = _fnum(m.group(1))
        if v:
            supports.append(v)
    for m in re.finditer(r"(?:阻力|压力|Resistance)[^$\d]{0,12}\$?\s*([\d,]+\.?\d*)", md, re.I):
        v = _fnum(m.group(1))
        if v:
            resistances.append(v)
    out["supports"] = supports
    out["resistances"] = resistances
    return out


# ---------------------------------------------------------------------------
# 核心：方向判定 + 仓位/杠杆/TP/SL 计算
# ---------------------------------------------------------------------------

def decide_direction(rating: str | None, action: str | None) -> tuple[str, str]:
    """
    返回 (方向, 理由)。方向 = long / short / hold。
    PM 评级（5 档）优先；缺失时回退 Trader Action（3 档）。
    """
    if rating in ("Buy", "Overweight"):
        return "long", f"PM 评级 {rating} → 做多"
    if rating in ("Sell", "Underweight"):
        return "short", f"PM 评级 {rating} → 做空"
    if rating == "Hold":
        return "hold", "PM 评级 Hold → 观望，不建议进场"
    # 评级缺失，回退 Trader action
    if action == "Buy":
        return "long", "Trader Action Buy（PM 评级缺失）→ 做多"
    if action == "Sell":
        return "short", "Trader Action Sell（PM 评级缺失）→ 做空"
    return "hold", "无明确方向信号 → 观望"


def resolve_levels(parsed_trader, parsed_pm, parsed_market, direction):
    """
    多源解析入场价 / 止损价 / ATR。优先级：
      Entry  : trader.Entry Price（计划入场区）> overlay.Entry Reference（last close）> market.当前价
      Stop   : overlay.Stop Loss（ATR 止损）> trader.Stop Loss > 由 ATR 推导
      ATR    : market.ATR > 由 stop 推导（stop ≈ entry ∓ 2·ATR）
    """
    entry = parsed_trader["entry"] or parsed_pm["ovl_entry_ref"] or parsed_market["current_price"]
    stop = parsed_pm["ovl_stop"] or parsed_trader["stop"]
    atr = parsed_market["atr"]

    # 由 stop 反推 ATR（若 stop 是 ATR 止损：stop = entry ∓ mult·ATR）
    if atr is None and entry and stop:
        atr = abs(entry - stop) / ATR_STOP_MULT

    # 仍无 stop：用 ATR 构造
    if stop is None and entry and atr:
        stop = entry - ATR_STOP_MULT * atr if direction == "long" else entry + ATR_STOP_MULT * atr

    return entry, stop, atr


def build_ticket(report_dir: Path, capital: float, profile: str,
                 allow_degraded: bool = False) -> dict:
    """读报告 + 算交易单。返回结构化 dict。

    ``allow_degraded``：报告是降级运行（有核心数据类目没拿到数据）时照常
    出单，只在单头挂警告；默认拒出。
    """
    def read(rel):
        p = report_dir / rel
        return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""

    trader_md = read("3_trading/trader.md")
    pm_md = read("5_portfolio/decision.md")
    market_md = read("1_analysts/market.md")

    parsed_trader = parse_trader(trader_md)
    parsed_pm = parse_pm_decision(pm_md)
    parsed_market = parse_market(market_md)

    # ticker 从目录名取：剥掉末尾 _YYYYMMDD_HHMMSS 时间戳
    ticker = re.sub(r"_\d{8}_\d{6}$", "", report_dir.name)

    asset_type = detect_asset_type(ticker)
    # 现货/永续判别（2026-09-19 known-issue 拍板落地）：overlay 只在
    # crypto_perp 运行渲染 Suggested Leverage / Est. Liquidation Price，
    # 现货 overlay 没有。但「无永续 bullet」单凭存在性不是现货铁证——
    # 退化的 perp 运行（close/ATR 拿不到 → perp 票据段整段为空）长一个样。
    # 只在覆盖层**健康**（entry 与 stop 都在）时才判现货：健康的 perp
    # 覆盖层必有永续 bullet，而缺价位的 perp 覆盖层缺 entry/stop——留在
    # perp 默认，票据随后走 missing_levels 诚实不出单，而不是出一张
    # 语义错误的现货单。无覆盖层的报告同样维持 perp 默认。
    if (
        asset_type == "crypto_perp"
        and _overlay_present(parsed_pm)
        and not parsed_pm["ovl_is_perp"]
        and parsed_pm["ovl_entry_ref"] is not None
        and parsed_pm["ovl_stop"] is not None
    ):
        asset_type = "crypto_spot"
    rating = parsed_pm["rating"]
    action = parsed_trader["action"]
    direction, dir_reason = decide_direction(rating, action)

    entry, stop, atr = resolve_levels(parsed_trader, parsed_pm, parsed_market, direction)

    # 熔断器护栏：回撤体制 no_new / hard_stop → 拒绝进场。round-9 S4：
    # risk manager 的 action=blocked 另有两个 regime 渲染为 normal 的成因
    # （sector cap 满 / invalid equity）——只认 regime 会给一张框架已拒绝
    # 部署新资金的报告照常出满杠杆进场单。blocked 的语义就是「拒绝部署」，
    # 票据必须同义拒绝，不区分成因。
    regime = parsed_pm["ovl_drawdown_regime"]
    blocked = (
        regime in ("no_new", "hard_stop")
        or parsed_pm["ovl_action"] == "blocked"
    )
    # 同义拒绝的另外两处（2026-12-13）：
    # ① 框架的可交易性判定是 NO_TRADE——此前只认熔断，一张 overlay 写着
    #   「Tradeability: NO_TRADE (critical_data_missing)」「Stop-loss not set」
    #   的报告照样出满杠杆进场单，止损还是拿 trader.md 里的 ATR 现推的。
    #   NO_TRADE 的语义就是「拒绝执行」，与熔断的 blocked 同级。
    # ② 报告是降级运行——评级是在缺核心数据的情况下给出的，按它定杠杆、
    #   止损和爆仓价等于把缺失当精确。--allow-degraded 是知情的逃生口。
    tradeability = parsed_pm.get("ovl_tradeability")
    untradeable = tradeability == "NO_TRADE"
    run_quality = read_run_quality(report_dir)
    degraded = run_quality["degraded"] and not allow_degraded

    ticket = {
        "ticker": ticker,
        "asset_type": asset_type,
        "report_dir": str(report_dir),
        "rating": rating,
        "trader_action": action,
        "direction": direction,
        "direction_reason": dir_reason,
        "entry": entry,
        "stop": stop,
        "atr": atr,
        "current_price": parsed_market["current_price"],
        "price_target_pm": parsed_pm["price_target"],
        "supports": parsed_market["supports"][:4],
        "resistances": parsed_market["resistances"][:4],
        "drawdown_regime": regime,
        "overlay_target_weight_pct": parsed_pm["ovl_target_weight"],
        "framework_positioning": parsed_trader["sizing"],
        "capital": capital,
        "risk_profile": profile,
        "blocked_by_breaker": blocked,
        "tradeability": tradeability,
        "tradeability_reason": parsed_pm.get("ovl_tradeability_reason"),
        "blocked_by_tradeability": untradeable,
        "run_quality": run_quality,
        "blocked_by_degraded": degraded,
    }

    if (direction == "hold" or blocked or entry is None or stop is None
            or untradeable or degraded):
        ticket["status"] = (
            "no_trade_breaker" if blocked
            else "no_trade_hold" if direction == "hold"
            else "no_trade_degraded" if degraded
            else "no_trade_tradeability" if untradeable
            else "missing_levels"
        )
        return ticket
    # 退化位价防护（与 render 路径的突破空序列防护同一缺陷类）：止损 = 入场
    # → stop_dist = 0 → 名义仓位除零掀翻整张单；入场 ≤ 0 是无效价（解析出
    # 的 0 / 负数）。Round-9 S4：止损距入场 < 1bp 同样不可交易（任何 venue
    # 的吃单费率都吞掉这个距离，名义仓位会爆到 1e11 USDT 级）——按退化拒出，
    # 不给一张荒谬数字的单。
    # Round-16：止损 ≤ 0 同样是无效价——此前只拦入场：trader.md 的
    # "Stop Loss: $0"、带负号的百分比（"-40"）、或 2·ATR 推导出的负止损
    # （ATR ≥ 入场/2 时 entry − 2·ATR < 0）都会以 stop_dist ≥ 100% 算出一张
    # 打在不存在价位上的「ok」单。多空两个方向的止损价都必须为正。
    if entry <= 0 or stop <= 0 or stop == entry or abs(entry - stop) / entry < 1e-4:
        ticket["status"] = "degenerate_levels"
        return ticket
    # 侧向校验（round-6）：overlay 只在 legacy 权重为正时渲染 LONG 形止损
    # （RiskManager.decide 的 long-only 约定），而本脚本的 direction 来自
    # markdown 评级——结构化 pm_rating 与 markdown 分歧（前者 Buy 后者
    # Underweight）、或 Underweight 档正 Kelly 权重，都会把「入场价下方的
    # 止损」交到一张空单手里。abs() 会吞掉侧向，止损落在空头盈利方向、
    # 永不触发，TP 阶梯与它同侧倒挂。如实拒出，不猜方向。
    if (direction == "long" and stop > entry) or (direction == "short" and stop < entry):
        ticket["status"] = "degenerate_levels"
        ticket["status_reason"] = (
            f"stop {stop:.6g} on wrong side of entry {entry:.6g} "
            f"for a {direction} ticket (overlay stop is long-form)"
        )
        return ticket

    # ---- 计算仓位 / 杠杆 / TP ----
    stop_dist = abs(entry - stop) / entry            # 止损百分比距离
    R_dollar = abs(entry - stop)                      # 每单位风险（1R）
    atr_pct = (atr / entry) if (atr and entry) else None
    risk_dollar = capital * RISK_FRAC[profile]        # 单笔风险预算
    notional = risk_dollar / stop_dist                # 名义仓位（核心：打止损恰好亏 risk_dollar）
    quantity = notional / entry

    strength = RATING_STRENGTH.get(rating, 1 if direction != "hold" else 0)
    # Round-12：与运行时 overlay 对齐——三个运行时消费方（overlay 票据段、
    # Candidate ticket、_sync_candidate_ticket）都把 advisory_leverage_cap
    # （交易所 leverageBracket 的 initialLeverage 档上限）喂进 compute_leverage，
    # 唯独本脚本没传；低上限合约（如 5x 档）的报告 overlay 写
    # "≤ 5.0x (… bracket 5x)"，同一份报告的手动执行单却打 10x、按 10x 算
    # 保证金与爆仓价。fail-soft：无 key / 无档位 / 离线 → None → 旧静态
    # 硬顶，行为与今天字节一致。
    bracket_cap = None
    if asset_type == "crypto_perp":
        try:
            bracket_cap = advisory_leverage_cap(ticker, notional)
        except Exception:  # noqa: BLE001 — advisory cap must never break the ticket
            bracket_cap = None
    L, caps = compute_leverage(
        stop_dist, atr_pct, asset_type, strength, profile,
        bracket_max_leverage=bracket_cap,
    )
    margin = notional / L
    margin_pct = margin / capital

    # 保证金占比护栏：>50% 提示过度集中
    margin_warn = margin_pct > 0.50

    # Round-13 [P2]：liquidation_price 此前不传 notional——缺省按
    # ASSUMED_NOTIONAL_USDT=50k 定 MMR 档，而这里的 notional 早已算出、
    # 且上面的 advisory_leverage_cap 也按它定档（round-12）：大 notional
    # 票据的爆仓价系统性用了偏低的 MMR（爆仓距离被高估）。改传真实
    # notional 定档，并对照 overlay 路径（perp_ticket_numbers 的
    # liq_mmr_basis 措辞）披露 MMR 假设来源。
    liq = liquidation_price(entry, L, direction, asset_type, notional=notional)
    liq_mmr = (
        mmr_for_notional(DEFAULT_USDT_M_BRACKETS, notional) if liq is not None else None
    )
    liq_mmr_basis = (
        f"default bracket ladder @ notional {notional:,.0f} USDT"
        if liq is not None else None
    )
    liq_refusal = None
    if liq is not None and (
        (direction == "long" and liq >= entry) or (direction == "short" and liq <= entry)
    ):
        # 真实档 MMR（+费用缓冲）≥ 1/L 时公式倒挂：触发价
        # entry×(1 − 1/L + MMR + fee) 翻到入场价错误一侧（多头在上方 /
        # 空头在下方）。倒挂数值不是「更保守的爆仓价」，是公式对该档位
        # 失效——拒绝渲染该行并注明原因，绝不输出倒挂数值。
        liq_refusal = (
            f"真实名义 {notional:,.0f} USDT 档 MMR {liq_mmr:.2%} + 费用 "
            f"{LIQ_FEE_RATE_EST:.2%} ≥ 1/L（L={L:.1f}）——公式倒挂，爆仓价落在"
            f"入场价{'上方' if direction == 'long' else '下方'}（错误侧），拒绝渲染倒挂数值"
        )
        liq = None
    liq_dist = (abs(entry - liq) / entry) if liq else None

    tps = take_profits(entry, stop, direction)

    ticket.update({
        "status": "ok",
        "stop_dist_pct": stop_dist,
        "R_dollar": R_dollar,
        "atr_pct": atr_pct,
        "risk_dollar": risk_dollar,
        "risk_frac": RISK_FRAC[profile],
        "notional": notional,
        "quantity": quantity,
        "leverage": L,
        "leverage_caps": caps,
        "margin": margin,
        "margin_pct_of_capital": margin_pct,
        "margin_warning": margin_warn,
        "liquidation_price": liq,
        "liquidation_dist_pct": liq_dist,
        # Round-13 [P2]：MMR 定档假设随单携带（JSON 消费方与渲染共用）。
        "liquidation_mmr": liq_mmr,
        "liquidation_mmr_basis": liq_mmr_basis,
        "liquidation_refusal_reason": liq_refusal,
        "take_profits": tps,
        "conviction_score": RATING_TO_CONFIDENCE.get(rating),
    })
    return ticket


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------

def _money(x, unit=""):
    if x is None:
        return "—"
    # %g 语义（有效数字），三档适配：大数千分位两位、常规 4 位小数、
    # 微价（<1e-3，PEPEUSDT 级合约）用科学计数法——.2f/.4f 会把 1.14e-5
    # 显示成 "$0"。
    if abs(x) >= 1000:
        s = f"{x:,.2f}"
    elif abs(x) >= 1e-3:
        s = f"{x:,.4f}".rstrip("0").rstrip(".")
    else:
        s = f"{x:.4g}"
    return f"{unit}{s}"


def _pct(x):
    return "—" if x is None else f"{x*100:.2f}%"


def _mult(x):
    return "—" if x is None else f"{x:.1f}×"


def _cap_word(n: int) -> str:
    """杠杆上限个数的中文数词（4→四 / 5→五）；其他数量退回阿拉伯数字。"""
    return {4: "四", 5: "五"}.get(n, str(n))


DIR_CN = {"long": "做多 🟢", "short": "做空 🔴", "hold": "观望 ⚪"}


def render_ticket(t: dict) -> str:
    lines = []
    lines.append(f"# 交易执行单 · {t['ticker']}  ({t['asset_type']})")
    lines.append(f"> 报告：`{t['report_dir']}`")
    lines.append(f"> 评级 `{t['rating']}` · Trader Action `{t['trader_action']}` · "
                 f"资金 {_money(t['capital'])} · 风险偏好 `{t['risk_profile']}`")
    lines.append("")

    if t.get("tradeability"):
        reason = t.get("tradeability_reason")
        lines.append(f"> 框架可交易性判定：`{t['tradeability']}`"
                     + (f"（{reason}）" if reason else ""))
    quality = t.get("run_quality") or {}
    if quality.get("degraded"):
        lines.append(
            f"> ⚠️ **降级运行**：{quality['core_sentinel_count']} 个核心数据类目没拿到可用数据，"
            "本单按 `--allow-degraded` 放行——评级是在缺数据的情况下给出的。")

    # ---- 不进场情形 ----
    if t["status"] in (
        "no_trade_hold", "no_trade_breaker", "no_trade_tradeability",
        "no_trade_degraded", "missing_levels", "degenerate_levels",
    ):
        if t["status"] == "no_trade_breaker":
            lines.append("## ⛔ 不建议进场 —— 框架风控拒绝部署")
            if t["drawdown_regime"] in ("no_new", "hard_stop"):
                lines.append(f"回撤体制 = **{t['drawdown_regime']}**（no_new/hard_stop）。"
                             "框架的 Kelly×Breaker×CVaR 层（回撤熔断器）已主动拒绝部署新资金。"
                             "此时硬上杠杆等于在回撤中接刀，应空仓等体制回到 normal/caution。")
            else:
                # Round-9 自审 R3：action=blocked 的另两个成因（sector cap
                # 满 / invalid equity）渲染 normal 体制——按成因如实措辞，
                # 不冒称回撤熔断。
                lines.append(
                    f"风控 Action = **blocked**（体制 {t['drawdown_regime']}；"
                    "常见成因：板块仓位上限已满 / 账户权益数据无效）。"
                    "框架已拒绝为该标的部署新资金，票据同义拒绝。")
        elif t["status"] == "degenerate_levels":
            lines.append("## ⚠️ 无法生成交易单 —— 价位退化")
            if t.get("status_reason"):
                # round-6 侧向校验（止损在错误一侧）携带自己的原因文案，
                # 比固定话术诚实——固定话术只对「止损=入场/非正价」成立。
                lines.append(f"{t['status_reason']}。方向与位价侧向矛盾"
                             "（overlay 止损按 long 形渲染），无法据此定尺；"
                             "请核对 trader.md / decision.md 的评级与位价来源。")
            else:
                lines.append(f"入场 {_money(t['entry'])} / 止损 {_money(t['stop'])}："
                             "止损距离为零（或入场价非正）。报告位价数据退化，"
                             "无法据此定尺；请核对 trader.md / decision.md 的位价来源。")
        elif t["status"] == "no_trade_hold":
            lines.append("## ⚪ 本笔观望，不建议进场")
            lines.append(f"{t['direction_reason']}。")
            lines.append("Hold 评级意味着多空力量均衡，强行套杠杆没有统计优势。"
                         "若你非要进场，至少等评级转为 Overweight/Underweight，"
                         "或价格突破关键位后再用本单的条件单逻辑。")
        elif t["status"] == "no_trade_degraded":
            core = quality.get("core_sentinel_count")
            lines.append("## ⛔ 不建议进场 —— 报告是降级运行")
            lines.append(
                f"这次分析有 **{core}** 个核心数据类目没拿到可用数据"
                "（见 complete_report.md 的「## Data Quality」段），评级是在缺数据的"
                "情况下给出的；据此定杠杆、止损和爆仓价，等于把缺失当成精确。")
            lines.append("先重跑分析（`run_robust.py` 默认把降级运行当失败重试）；"
                         "确认要按这份报告出单，加 `--allow-degraded`。")
        elif t["status"] == "no_trade_tradeability":
            reason = t.get("tradeability_reason")
            why = NO_TRADE_REASON_CN.get(reason)
            detail = f"`{reason}`：{why}" if why else (reason or "报告未给出原因")
            lines.append("## ⛔ 不建议进场 —— 框架判定不可交易")
            lines.append(f"风控覆盖层的 **Tradeability = NO_TRADE**（{detail}）。")
            lines.append("NO_TRADE 的语义是框架拒绝执行这笔交易，票据与它同义拒绝；"
                         "不要绕过它手动进场。")
        else:
            lines.append("## ⚠️ 无法生成交易单")
            lines.append("报告里没有可解析的入场价/止损价。请在 trader.md / decision.md "
                         "里补全 **Entry Price** / **Stop Loss**，或用 --report-dir 指定含"
                         "量化风控覆盖层的报告（risk_enabled=True 才会带 ATR 止损）。")
        lines.append("")
        lines.append(_disclaimer())
        return "\n".join(lines)

    # ---- 正常交易单 ----
    d = t["direction"]
    lines.append(f"## ① 方向：**{DIR_CN[d]}**")
    lines.append(f"{t['direction_reason']}")
    if t["conviction_score"] is not None:
        lines.append(f"_框架评级信心映射：{t['conviction_score']:.2f}"
                     f"（仅作透明展示，杠杆由方向强度+波动率+爆仓安全共同决定）_")
    lines.append("")

    lines.append("## ② 入场 / 止损 / 止盈")
    lines.append("| 项 | 值 | 说明 |")
    lines.append("|---|---|---|")
    lines.append(f"| 入场价 E | **{_money(t['entry'])}** | 计划建仓区 |")
    lines.append(f"| 止损价 S | **{_money(t['stop'])}** | 距入场 {_pct(t['stop_dist_pct'])}（1R = {_money(t['R_dollar'])}） |")
    for i, tp in enumerate(t["take_profits"], 1):
        tag = ["1.5R（首笔）", "3R（主仓）", "5R（尾仓）"][i - 1] if i <= 3 else ""
        lines.append(f"| 止盈 TP{i} | **{_money(tp)}** | {tag} |")
    # 结构位参考（不钳 TP，只提示可能的遇阻/支撑）。空生成器防护：
    # 突破叙事下可能所有已解析阻力都低于入场价（或支撑都高于入场价），
    # min()/max() 会抛 ValueError 掀翻整张单——此时如实跳过参考行。
    if d == "long" and t["resistances"]:
        above = [v for v in t["resistances"] if v > t["entry"]]
        if above:
            r = min(above)
            lines.append(f"| 结构参考·最近阻力 | {_money(r)} | 注意 TP 可能在此之前遇阻（突破则看下一档） |")
    if d == "short" and t["supports"]:
        below = [v for v in t["supports"] if v < t["entry"]]
        if below:
            s = max(below)
            lines.append(f"| 结构参考·最近支撑 | {_money(s)} | 注意 TP 可能在此之前企稳（跌破则看下一档） |")
    if t["price_target_pm"]:
        lines.append(f"| PM 目标价 | {_money(t['price_target_pm'])} | 组合经理给的参考 |")
    if t["liquidation_price"] is not None:
        ratio = (t["liquidation_dist_pct"] / t["stop_dist_pct"]) if t["stop_dist_pct"] else None
        rstr = f"，{ratio:.1f}× 止损距离（≥{LIQ_SAFETY:.0f}× 才安全）" if ratio else ""
        # Round-13 [P2]：MMR 假设来源披露（对照 overlay 路径已有的
        # liq_mmr_basis 措辞）——票据按真实名义定档，读者必须能看出这是
        # 静态默认档位表而非交易所实时档。
        mmr_note = (
            f"；含 MMR {t['liquidation_mmr']:.2%} + 费用 {LIQ_FEE_RATE_EST:.2%}；"
            f"{t['liquidation_mmr_basis']}"
            if t.get("liquidation_mmr") is not None else ""
        )
        lines.append(f"| 爆仓价(估) | {_money(t['liquidation_price'])} | "
                     f"距入场 {_pct(t['liquidation_dist_pct'])}{rstr}{mmr_note} |")
    elif t.get("liquidation_refusal_reason"):
        # Round-13 [P2]：真实档 MMR ≥ 1/L 公式倒挂——只注明拒绝原因，
        # 不渲染倒挂数值。
        lines.append(f"| 爆仓价(估) | **拒绝渲染** | {t['liquidation_refusal_reason']} |")
    lines.append("")

    lines.append("## ③ 仓位 / 杠杆 / 保证金")
    lines.append("| 项 | 值 | 说明 |")
    lines.append("|---|---|---|")
    lines.append(f"| 单笔最大亏损 | **{_money(t['risk_dollar'])}** | 资金的 {_pct(t['risk_frac'])}（{t['risk_profile']} 档：打止损恰好亏这么多） |")
    lines.append(f"| 名义仓位 | **{_money(t['notional'])}** | = 风险预算 ÷ 止损距离；占资金 {_pct(t['notional']/t['capital'])} |")
    lines.append(f"| 数量 | {_money(t['quantity'])} {_share_unit(t)} | 名义 ÷ 入场价 |")
    lines.append(f"| **建议杠杆** | **{_mult(t['leverage'])}** | "
                 f"见下方{_cap_word(len(t['leverage_caps']))}上限 |")
    lines.append(f"| 保证金(占用) | **{_money(t['margin'])}** | 占资金 {_pct(t['margin_pct_of_capital'])}"
                 + (" ⚠️ 过度集中，建议降风险预算" if t["margin_warning"] else "") + " |")
    lines.append("")

    c = t["leverage_caps"]
    rows = [
        ("爆仓安全上限 L_liq", c["L_liq"], f"1 ÷ ({LIQ_SAFETY:.0f} × 止损距离 {_pct(t['stop_dist_pct'])})，保证爆仓远在止损之外"),
        ("波动率上限 L_vol", c["L_vol"], f"K ÷ ATR% = {VOL_K.get(t['asset_type'])} ÷ {_pct(t['atr_pct'])}，高波动降杠杆"),
        ("信心上限 L_conv", c["L_conv"], f"方向强度 {t['rating']} × {t['risk_profile']} 档"),
        ("资产硬顶 L_hard", c["L_hard"], f"{t['asset_type']} 监管/sane 上限"),
    ]
    # Round-13 [P3]：caps 里有 L_bracket（round-12：交易所 leverageBracket
    # 的 initialLeverage 按真实 notional 定档）时追加一行——此前表格硬编码
    # 四行，bracket 生效时读者看不到真正绑住杠杆的那条上限；标题措辞
    # 同步按 caps 数量调整（四/五个上限）。
    if "L_bracket" in c:
        rows.append((
            "交易所档位上限 L_bracket", c["L_bracket"],
            f"leverageBracket initialLeverage（真实名义 {_money(t['notional'])} 所在档）",
        ))
    lines.append(f"### 杠杆是怎么来的（取{_cap_word(len(rows))}个上限的最小值）")
    lines.append("| 上限 | 值 | 依据 |")
    lines.append("|---|---|---|")
    for name, val, why in rows:
        flag = "  ← **生效**" if abs(val - t["leverage"]) < 1e-9 else ""
        lines.append(f"| {name} | {_mult(val)} | {why}{flag} |")
    lines.append("")

    lines.append("## ④ 执行建议")
    lines.append(_execution_plan(t))
    lines.append("")

    # 框架自带的仓位建议作为交叉校验
    if t["framework_positioning"] or t["overlay_target_weight_pct"]:
        lines.append("## ⑤ 与框架自带仓位建议的交叉校验")
        if t["overlay_target_weight_pct"] is not None:
            lines.append(f"- 框架量化风控层目标仓位：**{t['overlay_target_weight_pct']:.1f}%** 净值"
                         f"（Kelly×Breaker×CVaR；本单名义占资金 {_pct(t['notional']/t['capital'])}，含杠杆敞口）")
        if t["framework_positioning"]:
            lines.append(f"- Trader 原始仓位描述：{t['framework_positioning']}")
        if t["drawdown_regime"]:
            lines.append(f"- 回撤体制：**{t['drawdown_regime']}**")
        lines.append("")

    lines.append(_disclaimer())
    return "\n".join(lines)


def _share_unit(t):
    if t["asset_type"].startswith("crypto"):
        # BTCUSDT → BTC（展示基础币种）
        return re.sub(r"(USDT|USDC|BUSD)$", "", t["ticker"].upper())
    return "股"


def _execution_plan(t):
    d = t["direction"]
    tps = t["take_profits"]
    parts = [
        f"分批进场：首批用 {t['margin']:.0f} 保证金开 {_mult(t['leverage'])} 杠杆头寸；"
        f"若留有补仓预算，分 2–3 笔在入场区附近摊平。",
        f"止损铁律：价格触及 **{_money(t['stop'])}** 必须无条件平仓，不挪止损。"
        f"单笔最大亏损 {_money(t['risk_dollar'])}（资金的 {_pct(t['risk_frac'])}）。",
    ]
    if len(tps) >= 2:
        # Round-16：止损移到成本的方向随侧向——多头上移、空头下移。此前
        # 两侧都写「上移」：空头盈利后成本在价格上方，「上移到成本」等于
        # 把保护性止损挪到亏损一侧的指令。
        parts.append(
            f"分批止盈：到 TP1 {_money(tps[0])} 平 1/3 锁利并把止损"
            f"{'上' if d == 'long' else '下'}移到成本；"
            f"到 TP2 {_money(tps[1])} 再平 1/3；余仓用 "
            + ("价格回到成本下方" if d == "long" else "价格回到成本上方")
            + " 的移动止损（或跌破/突破 10 周线）离场。"
        )
    if t["asset_type"] == "crypto_perp":
        # 永续专属提示：现货无资金费率（spot 判别落地前，现货单也会收到
        # 这条永续合约提示——错误的执行语义）。
        parts.append("永续合约：留意资金费率（多头为正时持续扣费），隔夜成本会侵蚀收益；"
                     "设止损时给盘口噪音留 0.3–0.5% 缓冲，避免插针打穿。")
    return "\n".join(f"- {p}" for p in parts)


def _disclaimer():
    return ("---\n*免责声明：本单由 `scripts/trade_ticket.py` 依据固定分数法 + ATR 止损 + "
            "R 倍数止盈 + 爆仓安全杠杆公式生成，输入为 YiAlpha 的 LLM 分析结论。LLM 输出"
            "具非确定性，公式基于历史假设，杠杆交易有爆仓归零风险。不构成投资建议。*")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="YiAlpha 分析完成后生成交执行单（方向+杠杆+止盈止损+仓位）")
    ap.add_argument("--ticker", help="按 ticker 取最新报告")
    ap.add_argument("--report-dir", help="直接指定报告目录")
    ap.add_argument("--capital", type=float, help="本笔可动用资金（必填）")
    ap.add_argument("--risk-profile", choices=["conservative", "moderate", "aggressive"],
                    default="moderate", help="风险偏好（默认 moderate）")
    ap.add_argument("--json", action="store_true", help="输出 JSON（便于机器读取）")
    ap.add_argument("--allow-degraded", action="store_true",
                    help="报告是降级运行（有核心数据类目没拿到数据）时照常出单；默认拒出")
    args = ap.parse_args()

    capital = args.capital
    if capital is None:
        # 交互询问（SKILL.md 也可以让 Claude 先问好再传进来）
        try:
            capital = float(input("本笔可动用资金（金额）: ").strip().replace(",", ""))
        except (ValueError, EOFError):
            print("✗ 必须提供 --capital", file=sys.stderr)
            sys.exit(2)
    # Round-13 [P3]：`capital <= 0` 放行 NaN/Inf——NaN 与任何比较都是
    # False（`nan <= 0` 不成立），交互输入 "nan" 或 --capital inf 会直接
    # 灌进票据公式出 NaN 单。必须显式 isfinite（NaN/Inf/非正一律拒）。
    if not (capital > 0 and math.isfinite(capital)):
        print("✗ 资金必须 > 0 且为有限数", file=sys.stderr)
        sys.exit(2)

    report_dir = find_report(ticker=args.ticker, report_dir=args.report_dir)
    ticket = build_ticket(report_dir, capital, args.risk_profile,
                          allow_degraded=args.allow_degraded)

    if args.json:
        print(json.dumps(ticket, ensure_ascii=False, indent=2, default=str))
    else:
        print(render_ticket(ticket))


if __name__ == "__main__":
    main()
