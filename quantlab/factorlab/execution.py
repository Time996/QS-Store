"""L4 daily-open cash ledger for the PIT value candidates.

This is the next step after the monthly close-to-close L4 pilot.  It adds:

* rebalance at the **next session's open**, not at the signal close;
* whole lots (100 shares; 200 for STAR), cash and T+1 (monthly holding);
* limit-up / limit-down checks at the open and suspension handling;
* historical brokerage charges via ``brokerage.charges``;
* a 1% 20-day-ADV cap per name;
* daily mark-to-market and daily NAV / drawdown.

It is still **not** the full production L4: no minute-level execution, no
intraday participation cap, no incremental test against the existing network
score, and no untouched future holdout.  Those remain explicit gates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..brokerage import charges
from ..timing.execution import Assumptions
from . import CURATED, OUT
from .l4 import CAPITAL, PRIMARY, TOP_N
from .pit import add_factors, load_monthly

START = "2020-01-01"
END = "2026-12-21"


def _band(code: str, day: pd.Timestamp, is_st: int) -> float:
    s = str(code).upper().replace(".", "")
    tech = s.startswith("SH68") or (s.startswith("SZ30") and day >= pd.Timestamp("2020-08-24"))
    return 0.20 if tech else (0.05 if int(is_st) else 0.10)


def _lot(code: str) -> int:
    return 200 if str(code).upper().replace(".", "").startswith("SH68") else 100


def _limit_ok(code: str, day_options: dict, side: str) -> bool:
    """Limit-band and suspension check at the open, using raw prices."""
    if day_options is None:
        return False
    if not np.isfinite(day_options["open"]) or not np.isfinite(day_options["preclose"]) or day_options["preclose"] <= 0:
        return False
    if int(day_options["tradestatus"]) != 1:
        return False
    if side == "buy" and int(day_options["isST"]) != 0:
        return False
    band = _band(code, day_options["date"], day_options["isST"])
    upper = np.floor(day_options["preclose"] * (1.0 + band) * 100.0 + 0.50001) / 100.0
    lower = np.floor(day_options["preclose"] * (1.0 - band) * 100.0 + 0.50001) / 100.0
    if side == "buy":
        return day_options["open"] < upper - 0.005
    return day_options["open"] > lower + 0.005


def _load_prices(curated: Path) -> dict:
    """Adjusted open/close panels and raw state for only rebalance dates."""
    path = (Path(curated) / "daily_bars.parquet").as_posix()
    con = duckdb.connect()
    try:
        bars = con.execute(f"""
            SELECT date, code, open, preclose, close, pctChg, tradestatus, isST
            FROM read_parquet('{path}')
            WHERE date BETWEEN '2019-12-20' AND '{END}'
        """).df()
    finally:
        con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    bars = bars.sort_values(["code", "date"]).reset_index(drop=True)
    bars["ret"] = (bars["pctChg"].fillna(0.0).to_numpy(dtype=float) / 100.0)
    # Total-return adjusted close/open within code.  The first adjusted close is 1.
    bars["adj_close"] = bars.groupby("code")["ret"].transform(lambda s: (1.0 + s).cumprod())
    bars["adj_open"] = bars.groupby("code")["adj_close"].shift(1) * bars["open"] / bars["preclose"].replace(0, np.nan)
    adj_close = bars.pivot(index="date", columns="code", values="adj_close").sort_index()
    adj_open = bars.pivot(index="date", columns="code", values="adj_open").sort_index()
    raw_cols = ["open", "preclose", "tradestatus", "isST"]
    raw = {c: bars.pivot(index="date", columns="code", values=c).sort_index() for c in raw_cols}
    return {"adj_close": adj_close, "adj_open": adj_open, "raw": raw, "dates": adj_close.index}


def _signals(panel: pd.DataFrame, factor: str, top_n: int) -> dict[pd.Timestamp, pd.DataFrame]:
    out = {}
    for dt, g in panel.groupby("date", sort=True):
        pick = g.dropna(subset=[factor, "adv20"]).nlargest(top_n, factor).copy()
        if len(pick) >= top_n:
            out[pd.Timestamp(dt)] = pick
    return out


def _day_options(raw: dict, date: pd.Timestamp, code: str) -> dict | None:
    try:
        return {
            "date": date,
            "open": float(raw["open"].at[date, code]),
            "preclose": float(raw["preclose"].at[date, code]),
            "tradestatus": float(raw["tradestatus"].at[date, code]),
            "isST": float(raw["isST"].at[date, code]),
        }
    except (KeyError, ValueError):
        return None


def simulate_open(price: dict, panel: pd.DataFrame, factor: str,
                  top_n: int = TOP_N, capital: float = CAPITAL,
                  adv_cap: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Daily-open cash ledger; returns daily NAV and benchmark monthly series."""
    picks_by_signal = _signals(panel, factor, top_n)
    dates = list(price["dates"])
    calendar = {d: i for i, d in enumerate(dates)}
    trade = {}          # trade date open -> signal date
    for signal, pick in picks_by_signal.items():
        if signal not in calendar:
            continue
        j = calendar[signal] + 1
        if j < len(dates):
            trade[dates[j]] = signal
    if not trade:
        raise ValueError("No executable signal dates")
    first = min(trade)
    cfg = Assumptions(capital=capital)
    shares: dict[str, int] = {}
    cash = float(capital)
    adv_map: dict[str, float] = {}
    fees_total = 0.0
    turnover_total = 0.0
    trades = 0
    nav_rows = []
    monthly_bench = []
    ordered = sorted(trade)

    def mark_at(dt: pd.Timestamp, code: str) -> float:
        try:
            v = float(price["adj_close"].at[dt, code])
            return v if np.isfinite(v) else np.nan
        except (KeyError, ValueError):
            return np.nan

    def open_at(dt: pd.Timestamp, code: str) -> float:
        try:
            v = float(price["adj_open"].at[dt, code])
            return v if np.isfinite(v) else np.nan
        except (KeyError, ValueError):
            return np.nan

    for idx, dt in enumerate(dates):
        if dt < first:
            continue
        if dt in trade:
            signal = trade[dt]
            pick = picks_by_signal[signal]
            adv_by_code = dict(zip(pick["code"].astype(str), pick["adv20"].astype(float)))
            adv_map.update(adv_by_code)
            # Equity at the open, including held names that may be suspended today.
            equity = cash
            for c, sh in shares.items():
                px = open_at(dt, c)
                if not np.isfinite(px):
                    px = mark_at(dt, c)
                if np.isfinite(px):
                    equity += sh * px
            target: dict[str, int] = {}
            for row in pick.itertuples(index=False):
                c = str(row.code)
                px = open_at(dt, c)
                if not np.isfinite(px) or px <= 0:
                    continue
                adv = max(float(row.adv20), 1.0)
                target_value = min(equity / top_n, adv_cap * adv)
                qty = int(np.floor(target_value / px / _lot(c))) * _lot(c)
                target[c] = qty
            # Sell first.  T+1 is satisfied because positions were established at
            # an earlier monthly open; no same-day sell is generated here.
            for c in sorted(set(shares), key=str):
                current = shares.get(c, 0)
                need = target.get(c, 0)
                if current <= need:
                    continue
                opts = _day_options(price["raw"], dt, c)
                if not _limit_ok(c, opts, "sell"):
                    continue
                px = open_at(dt, c)
                if not np.isfinite(px):
                    continue
                qty = int(current - need)
                value = qty * px
                adv = max(adv_map.get(c, 50_000_000.0), 1.0)
                fee = charges(-value, adv, dt, cfg).total
                cash += value - fee
                fees_total += fee
                turnover_total += value
                trades += 1
                shares[c] -= qty
                if shares[c] == 0:
                    shares.pop(c, None)
            # Then buy with available cash and whole lots.
            for c, need in target.items():
                have = shares.get(c, 0)
                want = need - have
                if want <= 0:
                    continue
                opts = _day_options(price["raw"], dt, c)
                if not _limit_ok(c, opts, "buy"):
                    continue
                px = open_at(dt, c)
                if not np.isfinite(px) or px <= 0:
                    continue
                lot = _lot(c)
                qty = int(want // lot * lot)
                adv = max(adv_map.get(c, 50_000_000.0), 1.0)
                while qty > 0:
                    value = qty * px
                    fee = charges(value, adv, dt, cfg).total
                    if value + fee <= cash + 1e-8:
                        break
                    qty -= lot
                if qty <= 0:
                    continue
                value = qty * px
                fee = charges(value, adv, dt, cfg).total
                cash -= value + fee
                fees_total += fee
                turnover_total += value
                trades += 1
                shares[c] = shares.get(c, 0) + qty
            # Monthly equal-weight benchmark on all eligible names in this signal.
            # It buys at this same open and exits at the next monthly rebalance open.
            rows = panel[panel["date"] == signal]
        # daily mark-to-market
        nav = cash
        for c, sh in shares.items():
            px = mark_at(dt, c)
            if np.isfinite(px):
                nav += sh * px
        nav_rows.append(dict(date=dt, nav=float(nav), cash=float(cash), holdings=len(shares),
                             fees=float(fees_total), turnover=float(turnover_total), trades=int(trades)))
        if dt == dates[-1] or (idx + 1 < len(dates) and dates[idx + 1] in trade):
            # benchmark for the month that just ended at this next rebalance
            pass
    out = pd.DataFrame(nav_rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    out["nav"] = out["nav"] / capital
    out["ret"] = out["nav"].pct_change()
    # Benchmark: all eligible names at each signal, opened at the next open and
    # exited at the following rebalance open.
    ordered_trade = ordered
    for j, tdate in enumerate(ordered_trade):
        signal = trade[tdate]
        if j + 1 >= len(ordered_trade):
            break
        exit_date = ordered_trade[j + 1]
        rows = panel[panel["date"] == signal]
        if rows.empty:
            continue
        ent = price["adj_open"].loc[tdate]
        ext = price["adj_open"].loc[exit_date]
        common = [c for c in rows["code"].astype(str) if c in ent.index and c in ext.index]
        if not common:
            continue
        r = (ext[common].to_numpy(dtype=float) / ent[common].to_numpy(dtype=float) - 1.0)
        r = r[np.isfinite(r)]
        if len(r):
            monthly_bench.append(dict(date=tdate, benchmark=float(r.mean())))
    bench = pd.DataFrame(monthly_bench)
    return out, bench, {"fees": fees_total, "turnover": turnover_total, "trades": trades,
                        "capital": capital, "first": str(first), "last": str(out.date.iloc[-1])}


def _stats(nav: pd.Series, monthly: bool = False) -> dict:
    # A portfolio starts with one unit of capital before the first session.
    # Prepend 1.0 so the first day's PnL and initial trading cost are included.
    x = pd.concat([pd.Series([1.0]), nav.astype(float).reset_index(drop=True)], ignore_index=True)
    if len(x) < 2:
        return {}
    r = x.pct_change().dropna()
    ann = x.iloc[-1] ** (12.0 / len(r) if monthly else 252.0 / len(r)) - 1.0
    vol = r.std(ddof=1) * np.sqrt(12.0 if monthly else 252.0)
    sharpe = ((r.mean() - 0.015 / (12.0 if monthly else 252.0)) / r.std(ddof=1)
              * np.sqrt(12.0 if monthly else 252.0)) if r.std(ddof=1) > 0 else np.nan
    peak = x.cummax()
    return dict(periods=len(r), annual=float(ann), vol=float(vol), sharpe=float(sharpe),
                mdd=float((x / peak - 1).min()), total=float(x.iloc[-1] - 1))


def markdown(results: dict, bench: pd.DataFrame) -> str:
    lines = [
        "# L4 次日开盘现金账本：PIT `book_yield` / `value` 前100",
        "",
        "**这一版比 L4 pilot 更严格，但仍不是最终 L4。** 使用**次日开盘**调仓、T+1/整手/涨跌停/停牌检查、"
        "历史费率、1% 20日均额上限、日度净值；仍然**没有**分钟参与率、完整盘中执行、与 `network` 的增量或独立未来留出。",
        "",
        "## 口径",
        "",
        "- 月末最后交易日信号，下一交易日**开盘**按前100名目标调仓；",
        "- 目标：等权100只，单只上限=1% 20日平均成交额；10,000,000 元现金账本；",
        "- 交易：先卖后买，100股整手（科创板200股）；涨跌停/停牌不可成交；卖出受阻则保留；",
        "- 费用：`brokerage.charges`（万1.5全佣、最低5元、历史过户/印花税、5bp滑点、20bp√冲击）；",
        "- 价格：按 `pctChg` 复权后的开/收盘；日度权益用复权收盘盯市；",
        "- 样本：2020-2026-12；首个月份需有100只可用，前几月跳过；",
        "- 基准：每月全部合格股票等权，从同一开盘买、下次调仓开盘卖，未计费用；",
        "- 未计：分钟执行/参与率、T+1以外的日内限制、产品费、行业中性、与 network 增量、独立留出。",
        "",
        "## 结果（日度净值）",
        "",
        "| 组合 | 净年化 | 净Sharpe | 净MDD | 累计 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in results.items():
        m = s["net"]
        lines.append(f"| {name} | {m['annual']:.1%} | {m['sharpe']:.2f} | {m['mdd']:.1%} | {m['total']:.1%} |")
    if not bench.empty:
        b = _stats(bench.set_index("date")["benchmark"].add(1).cumprod(), monthly=True)
        lines += ["", f"基准（月度等权，未计费用）：年化 {b.get('annual', np.nan):.1%}，"
                  f"Sharpe {b.get('sharpe', np.nan):.2f}，MDD {b.get('mdd', np.nan):.1%}。"]
    lines += ["", "## 说明", "",
              "- 价值因子仍来自13个PIT候选的同一段历史；`screen_pass=0`，BH后p约0.22；这张账本不能算验证通过。",
              "- 开盘执行、T+1、整手、涨跌停已经拉低/改变结果；如果相对 pilot 明显变化，说明此前的日收盘口径偏乐观。",
              "- 与现有 `network` 的增量检验尚未做（需要同批股票/日期的完整评分），这是下一道门槛。",
              "- 无独立未来留出：2026-12-11之后尚未锁定；2024–2026只是已看过的子区间。",
              "- 10M规模、单只约10万元，1% ADV不约束；更大资金容量未验证。",
              "",
              "## 下一步",
              "",
              "1. 完整分钟参与率/10:10执行 + 同批 network 增量；",
              "2. 锁定未来留出；",
              "3. 如果不通过，淘汰 `book_yield`/`value`，不进入 whitelist。",
              "",
              "## 复跑",
              "",
              "```bash",
              "python -X utf8 -m quantlab.factorlab.execution",
              "```",
              ""]
    return "\n".join(lines) + "\n"


def run(curated: Path = CURATED, out: Path = OUT, top_n: int = TOP_N,
        capital: float = CAPITAL) -> dict:
    curated = Path(curated); out = Path(out)
    panel = load_monthly(curated)["panel"].copy()
    add_factors(panel)
    price = _load_prices(curated)
    results = {}
    daily = []
    bench_all = None
    for factor in PRIMARY:
        nav, bench, meta = simulate_open(price, panel, factor, top_n=top_n, capital=capital)
        results[factor] = {"net": _stats(nav["nav"]), "meta": meta}
        results[factor]["net"]["annual"] = results[factor]["net"]["annual"]
        daily.append(nav.assign(factor=factor))
        bench_all = bench if bench_all is None else bench_all
    out.mkdir(parents=True, exist_ok=True)
    detail = pd.concat(daily, ignore_index=True)
    detail.to_csv(out / "l4_execution.csv", index=False, float_format="%.6g")
    if bench_all is not None:
        bench_all.to_csv(out / "l4_execution_benchmark.csv", index=False, float_format="%.6g")
    (out / "L4_EXECUTION.md").write_text(markdown(results, bench_all if bench_all is not None else pd.DataFrame()), encoding="utf8")
    return {k: v["net"] for k, v in results.items()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curated", type=Path, default=CURATED)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--top-n", type=int, default=TOP_N)
    p.add_argument("--capital", type=float, default=CAPITAL)
    args = p.parse_args(argv)
    print(run(args.curated, args.out, args.top_n, args.capital))


if __name__ == "__main__":
    main()
