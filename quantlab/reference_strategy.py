from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from .backtest import compute_performance_metrics
from .config import load_settings
from .db import connect, init_db
from .reference import _mean_available, _pct_rank
from .utils import now_iso, to_native, write_json


def load_strategy_config(root: str | Path | None = None) -> dict[str, Any]:
    settings = load_settings(root)
    path = settings["paths"].root / "config" / "reference_strategy.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_pit_fundamentals(root: str | Path | None = None) -> pd.DataFrame:
    settings = load_settings(root)
    ref_dir = settings["paths"].root / "data" / "reference"
    frame = pd.read_csv(ref_dir / "ref_fundamentals_history.csv", dtype={"SECURITY_CODE": str})
    frame["symbol"] = frame["SECURITY_CODE"].astype(str).str.zfill(6)
    for col in ("YSTZ", "SJLTZ", "WEIGHTAVG_ROE", "XSMLL", "MGJYXJJE", "BASIC_EPS"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["REPORTDATE"] = frame["REPORTDATE"].astype(str).str[:10]
    frame["NOTICE_DATE"] = frame["NOTICE_DATE"].astype(str).str[:10]
    q = pd.to_datetime(frame["REPORTDATE"]).dt.month // 3
    frame["quarter"] = q.astype(int)
    frame["roe_annualized"] = frame["WEIGHTAVG_ROE"] * 4.0 / frame["quarter"].clip(lower=1)
    frame["ocf_to_profit"] = frame["MGJYXJJE"] / frame["BASIC_EPS"].where(frame["BASIC_EPS"] > 0)
    frame["high_growth"] = (frame["YSTZ"] >= 15.0) & (frame["SJLTZ"] >= 20.0)
    frame["high_quality"] = (frame["roe_annualized"] >= 15.0) & (frame["XSMLL"] >= 20.0)
    frame["bucket"] = np.select(
        [
            frame["high_growth"] & frame["high_quality"],
            frame["high_growth"],
            frame["high_quality"],
        ],
        ["gq", "growth_only", "quality_only"],
        default="neither",
    )
    return frame.sort_values(["symbol", "NOTICE_DATE", "REPORTDATE"]).reset_index(drop=True)


def pit_snapshot(frame: pd.DataFrame, signal_date: str) -> pd.DataFrame:
    """Latest report whose notice date is strictly before the signal date."""
    eligible = frame[frame["NOTICE_DATE"] < str(signal_date)]
    if eligible.empty:
        return eligible
    return (
        eligible.sort_values(["symbol", "NOTICE_DATE", "REPORTDATE"])
        .groupby("symbol", as_index=False)
        .tail(1)
        .set_index("symbol")
    )


def _rank_scores(snapshot: pd.DataFrame) -> pd.DataFrame:
    snapshot = snapshot.copy()
    snapshot["growth_score"] = _mean_available(
        [_pct_rank(snapshot["YSTZ"]), _pct_rank(snapshot["SJLTZ"])]
    )
    snapshot["quality_score"] = _mean_available(
        [
            _pct_rank(snapshot["roe_annualized"]),
            _pct_rank(snapshot["XSMLL"]),
            _pct_rank(snapshot["ocf_to_profit"]),
        ]
    )
    snapshot["gq_score"] = 0.5 * snapshot["growth_score"] + 0.5 * snapshot["quality_score"]
    return snapshot


def _last_trading_dates(calendar: list[pd.Timestamp]) -> list[pd.Timestamp]:
    series = pd.Series(calendar)
    grouped = series.groupby(series.dt.strftime("%Y-%m")).max()
    return [pd.Timestamp(v) for v in grouped.tolist()]


def _select_top(
    snapshot: pd.DataFrame,
    eligible: dict[str, bool],
    industries: dict[str, str],
    top_n: int,
    max_industry: int,
) -> list[str]:
    ranked = snapshot[snapshot.index.map(lambda s: eligible.get(s, False))].copy()
    ranked = ranked.sort_values(["gq_score", "growth_score", "quality_score"], ascending=False)
    selected: list[str] = []
    counts: Counter = Counter()
    for symbol in ranked.index:
        if not eligible.get(symbol, False):
            continue
        industry = industries.get(symbol, "未分类")
        if counts[industry] >= max_industry:
            continue
        selected.append(symbol)
        counts[industry] += 1
        if len(selected) >= top_n:
            break
    return selected


def _execute_rebalance(
    *,
    shares: dict[str, float],
    cash: float,
    prices: pd.Series,
    targets: dict[str, float],
    commission_rate: float,
    slippage_rate: float,
    stamp_rate: float,
) -> tuple[dict[str, float], float, list[dict[str, Any]], float]:
    """Execute to target weights (sum<=1) at current prices, charging costs.

    Returns new shares, new cash, trade rows and turnover (sum|trade|/equity_pre).
    """
    equity_pre = cash + sum(shares.get(s, 0.0) * float(prices.get(s, 0.0)) for s in shares)
    if equity_pre <= 0:
        return shares, cash, [], 0.0
    target_weights = {s: max(0.0, float(w)) for s, w in targets.items() if w > 0}
    total_w = sum(target_weights.values())
    if total_w > 1.0:
        target_weights = {s: w / total_w for s, w in target_weights.items()}
        total_w = 1.0
    current_values = {s: shares.get(s, 0.0) * float(prices.get(s, 0.0)) for s in set(shares) | set(target_weights)}
    buy_rate = commission_rate + slippage_rate
    sell_rate = commission_rate + slippage_rate + stamp_rate

    target_values = {s: w * equity_pre for s, w in target_weights.items()}
    deltas = {s: target_values.get(s, 0.0) - current_values.get(s, 0.0) for s in current_values}
    cost = sum((d * buy_rate if d > 0 else -d * sell_rate) for d in deltas.values())
    # If costs would overdraw the cash left by target weights, scale stock targets down.
    for _ in range(4):
        residual_cash = equity_pre - sum(target_values.values()) - cost
        if residual_cash >= -1e-9 or sum(target_values.values()) <= 0:
            break
        scale = max(0.0, (equity_pre - cost) / equity_pre)
        target_values = {s: v * scale for s, v in target_values.items()}
        target_weights = {s: w * scale for s, w in target_weights.items()}
        deltas = {s: target_values.get(s, 0.0) - current_values.get(s, 0.0) for s in current_values}
        cost = sum((d * buy_rate if d > 0 else -d * sell_rate) for d in deltas.values())

    trades: list[dict[str, Any]] = []
    for s in sorted(deltas, key=lambda k: deltas[k]):
        d = deltas[s]
        if abs(d) < 1e-8:
            continue
        price = float(prices.get(s, 0.0))
        if price <= 0:
            continue
        action = "buy" if d > 0 else "sell"
        rate = buy_rate if d > 0 else sell_rate
        trades.append(
            {
                "symbol": s,
                "action": action,
                "delta_value": round(d, 6),
                "price": round(price, 4),
                "cost": round(abs(d) * rate, 6),
            }
        )
    new_shares: dict[str, float] = {}
    for s, v in target_values.items():
        price = float(prices.get(s, 0.0))
        if v > 1e-9 and price > 0:
            new_shares[s] = v / price
    new_cash = equity_pre - sum(target_values.values()) - cost
    if new_cash < 0 and new_cash > -1e-6:
        new_cash = 0.0
    turnover = sum(abs(d) for d in deltas.values()) / equity_pre
    return new_shares, max(0.0, float(new_cash)), trades, float(turnover)


def _run_backtest(
    *,
    schedule: dict[pd.Timestamp, dict[str, Any]],
    mode: str,
    prices: pd.DataFrame,
    calendar: list[pd.Timestamp],
    rule_cfg: dict[str, Any],
    costs: dict[str, float],
) -> tuple[pd.Series, list[dict[str, Any]], list[dict[str, Any]], float]:
    """Run monthly (or band) rebalancing for strategy or equal-weight benchmark."""
    shares: dict[str, float] = {}
    cash = 1.0
    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    rebalance_rows: list[dict[str, Any]] = []
    previous_signal: str | None = None
    total_traded = 0.0
    equity_pre_sum = 0.0
    n_rebalances = 0
    for day in calendar:
        step = schedule.get(day)
        if step is not None:
            prices_today = prices.loc[day]
            equity_pre = cash + sum(shares.get(s, 0.0) * float(prices_today.get(s, 0.0)) for s in shares)
            current_weights = {
                s: (shares.get(s, 0.0) * float(prices_today.get(s, 0.0)) / equity_pre) if equity_pre > 0 else 0.0
                for s in set(shares)
            }
            if mode == "strategy":
                selected = step["selected"]
                n = len(selected)
                base = min(1.0 / max(n, 1), float(rule_cfg["max_single_weight"]))
                band_low = base * float(rule_cfg["hold_band_low"])
                band_high = base * float(rule_cfg["hold_band_high"])
                # prior20 is stored in percent points (e.g. 12.5 = +12.5%).
                no_add_above = float(rule_cfg["no_add_prior20_above"]) * 100.0
                targets: dict[str, float] = {}
                for s in selected:
                    cw = current_weights.get(s, 0.0)
                    if s in shares:
                        if cw > band_high:
                            targets[s] = base  # trim back to base after a strong run
                        elif cw < band_low:
                            # add on pullback only; do not chase a >20% 20-day run
                            targets[s] = cw if float(step["prior20"].get(s, 0.0)) > no_add_above else base
                        else:
                            targets[s] = cw  # inside hold band: no trade
                    else:
                        targets[s] = base
                # residual weight to cash; if targets exceed 1 they are scaled in _execute_rebalance.
            else:
                selected = step["selected"]
                targets = {s: 1.0 / len(selected) for s in selected} if selected else {}
            new_shares, new_cash, trades, turnover = _execute_rebalance(
                shares=shares,
                cash=cash,
                prices=prices_today,
                targets=targets,
                commission_rate=costs["commission"],
                slippage_rate=costs["slippage"],
                stamp_rate=costs["stamp"],
            )
            total_cost = sum(t["cost"] for t in trades)
            for tr in trades:
                tr.update(
                    {
                        "date": day.strftime("%Y-%m-%d"),
                        "signal_date": step.get("signal_date"),
                        "strategy": step.get("strategy", mode),
                    }
                )
                trade_rows.append(tr)
            total_traded += sum(abs(t["delta_value"]) for t in trades)
            equity_pre_sum += equity_pre
            n_rebalances += 1
            rebalance_rows.append(
                {
                    "date": day.strftime("%Y-%m-%d"),
                    "signal_date": step.get("signal_date"),
                    "selected": selected,
                    "n_selected": len(selected),
                    "equity_pre": round(equity_pre, 6),
                    "turnover_ratio": round(turnover, 4),
                    "cost": round(total_cost, 6),
                    "cash_after": round(new_cash, 6),
                }
            )
            shares, cash = new_shares, new_cash
        equity = cash + sum(shares.get(s, 0.0) * float(prices.loc[day].get(s, 0.0)) for s in shares)
        equity_rows.append({"date": day.strftime("%Y-%m-%d"), "equity": equity})
    eq = pd.Series(
        [row["equity"] for row in equity_rows],
        index=pd.to_datetime([row["date"] for row in equity_rows]),
        dtype=float,
    )
    if len(eq) and eq.iloc[0] > 0:
        eq = eq / eq.iloc[0]
    years = max(len(eq) / 252.0, 1e-9)
    mean_equity = equity_pre_sum / n_rebalances if n_rebalances else 0.0
    annual_turnover = (total_traded / mean_equity / years) if mean_equity > 0 else 0.0
    return eq, trade_rows, rebalance_rows, float(annual_turnover)


def build_reference_strategy(
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    log=print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    repo = paths.root
    cfg = load_strategy_config(root)
    ref_dir = repo / "data" / "reference"
    prices = pd.read_csv(ref_dir / "ref_daily_prices.csv", dtype={"symbol": str})
    prices["symbol"] = prices["symbol"].str.zfill(6)
    prices = prices[prices["date"] <= as_of].copy()
    prices["date"] = pd.to_datetime(prices["date"])
    close = prices.pivot_table(index="date", columns="symbol", values="close_adj", aggfunc="last").sort_index()
    amount = prices.pivot_table(index="date", columns="symbol", values="amount", aggfunc="sum").sort_index()
    close = close.ffill()
    pit = load_pit_fundamentals(root)

    init_db(paths.db_path)
    conn = connect(paths.db_path)
    try:
        industry_df = pd.read_sql_query(
            "SELECT symbol, name, industry FROM fm_market WHERE asset_type='stock'", conn
        )
        bench_df = pd.read_sql_query(
            "SELECT date, close FROM index_daily WHERE index_code='000300' AND date <= ? ORDER BY date",
            conn,
            params=(as_of,),
        )
    finally:
        conn.close()
    industry_df["symbol"] = industry_df["symbol"].astype(str).str.zfill(6)
    industries = dict(zip(industry_df["symbol"], industry_df["industry"].fillna("未分类")))
    names = dict(zip(industry_df["symbol"], industry_df["name"]))
    benchmarks_raw = bench_df.set_index("date")["close"].astype(float)
    benchmarks_raw.index = pd.to_datetime(benchmarks_raw.index)

    threshold_cfg = cfg["thresholds"]
    top_n = int(cfg["top_n"])
    max_industry = int(cfg["max_industry_names"])
    min_amount = float(cfg["min_amount_20d"])
    start_signal_month = str(cfg.get("start_signal_month", "2025-02"))
    calendar = [pd.Timestamp(d) for d in close.index]
    month_ends = [
        d for d in _last_trading_dates(calendar)
        if d.strftime("%Y-%m") >= start_signal_month
    ]
    backtest_signal_dates = [d for d in month_ends if d < pd.Timestamp(as_of)]
    current_signal_date = pd.Timestamp(as_of)
    all_signal_dates = backtest_signal_dates + [current_signal_date]
    schedule: dict[pd.Timestamp, dict[str, Any]] = {}
    benchmark_schedule: dict[pd.Timestamp, dict[str, Any]] = {}
    current_signal: dict[str, Any] | None = None
    signals_meta: list[dict[str, Any]] = []
    for signal_date in all_signal_dates:
        # Execution = first trading day strictly after the signal; current signal has no execution yet.
        later = [d for d in calendar if d > signal_date]
        exec_date = later[0] if later else None
        if exec_date is None and signal_date != current_signal_date:
            continue
        snap = _rank_scores(pit_snapshot(pit, signal_date.strftime("%Y-%m-%d")))
        if snap.empty:
            continue
        trailing_amount = amount.loc[:signal_date].tail(20).mean()
        trailing_amount = trailing_amount.reindex(close.columns)
        price_ok = close.loc[signal_date].notna()
        prior20 = close.loc[:signal_date].pct_change(fill_method=None).tail(1).iloc[0] * 100.0
        eligible = {}
        for symbol in close.columns:
            if symbol not in snap.index:
                continue
            if not bool(snap.at[symbol, "high_growth"] and snap.at[symbol, "high_quality"]):
                continue
            if not bool(price_ok.get(symbol, False)):
                continue
            amt = trailing_amount.get(symbol, np.nan)
            if not pd.notna(amt) or float(amt) < min_amount:
                continue
            eligible[symbol] = True
        selected = _select_top(snap, eligible, industries, top_n, max_industry)
        all_gq = [
            s for s in snap.index
            if bool(snap.at[s, "high_growth"] and snap.at[s, "high_quality"])
            and bool(price_ok.get(s, False))
            and pd.notna(trailing_amount.get(s, np.nan))
            and float(trailing_amount.get(s, np.nan)) >= min_amount
        ]
        all_liquid = [
            s for s in close.columns
            if bool(price_ok.get(s, False))
            and pd.notna(trailing_amount.get(s, np.nan))
            and float(trailing_amount.get(s, np.nan)) >= min_amount
        ]
        meta = {
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "selected": selected,
            "all_gq": all_gq,
            "prior20": {s: float(prior20.get(s, 0.0)) for s in selected},
            "gq_scores": {
                s: {
                    "gq_score": round(float(snap.at[s, "gq_score"]), 1),
                    "growth_score": round(float(snap.at[s, "growth_score"]), 1),
                    "quality_score": round(float(snap.at[s, "quality_score"]), 1),
                }
                for s in selected
            },
        }
        signals_meta.append(meta)
        if exec_date is not None:
            schedule[exec_date] = {
                **meta,
                "strategy": "高增长高质量·参考调仓策略",
            }
            benchmark_schedule[exec_date] = {
                "signal_date": signal_date.strftime("%Y-%m-%d"),
                "selected": all_gq,
                "strategy": "gq_universe_ew",
            }
            # All-universe EW benchmark uses separate schedule below.
        else:
            current_signal = meta
        meta["exec_date"] = exec_date.strftime("%Y-%m-%d") if exec_date is not None else None

    # All-universe equal-weight benchmark schedule.
    all_schedule: dict[pd.Timestamp, dict[str, Any]] = {}
    for signal_date in all_signal_dates:
        later = [d for d in calendar if d > signal_date]
        if not later:
            continue
        exec_date = later[0]
        snap = _rank_scores(pit_snapshot(pit, signal_date.strftime("%Y-%m-%d")))
        trailing_amount = amount.loc[:signal_date].tail(20).mean().reindex(close.columns)
        price_ok = close.loc[signal_date].notna()
        all_liquid = [
            s for s in close.columns
            if bool(price_ok.get(s, False))
            and pd.notna(trailing_amount.get(s, np.nan))
            and float(trailing_amount.get(s, np.nan)) >= min_amount
        ]
        all_schedule[exec_date] = {
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "selected": all_liquid,
            "strategy": "ref_universe_ew",
        }

    # Re-run strategy and benchmarks from common start.
    if not schedule:
        raise RuntimeError("策略回测没有任何可执行的调仓信号")
    first_exec = min(schedule)
    sim_calendar = [d for d in calendar if d >= first_exec]
    strategy_schedule = {d: v for d, v in schedule.items() if d >= first_exec}
    gq_schedule = {d: v for d, v in benchmark_schedule.items() if d >= first_exec}
    all_ew_schedule = {d: v for d, v in all_schedule.items() if d >= first_exec}
    costs = {
        "commission": float(cfg["costs"]["commission_bps"]) / 10000.0,
        "slippage": float(cfg["costs"]["slippage_bps"]) / 10000.0,
        "stamp": float(cfg["costs"]["stamp_duty_bps_sell"]) / 10000.0,
    }
    rule_cfg = {
        "max_single_weight": cfg["max_single_weight"],
        "hold_band_low": cfg["hold_band_low"],
        "hold_band_high": cfg["hold_band_high"],
        "no_add_prior20_above": cfg["no_add_prior20_above"],
    }
    eq_strategy, trade_rows, rebalance_rows, turn_strategy = _run_backtest(
        schedule=strategy_schedule,
        mode="strategy",
        prices=close,
        calendar=sim_calendar,
        rule_cfg=rule_cfg,
        costs=costs,
    )
    eq_gq, _, _, turn_gq = _run_backtest(
        schedule=gq_schedule,
        mode="equal",
        prices=close,
        calendar=sim_calendar,
        rule_cfg=rule_cfg,
        costs=costs,
    )
    eq_all, _, _, turn_all = _run_backtest(
        schedule=all_ew_schedule,
        mode="equal",
        prices=close,
        calendar=sim_calendar,
        rule_cfg=rule_cfg,
        costs=costs,
    )
    csi = benchmarks_raw.reindex(sim_calendar).ffill()
    csi = csi / csi.iloc[0]
    csi = csi.reindex(eq_strategy.index).ffill()
    # Trim all series to common valid index.
    common = eq_strategy.index.intersection(eq_gq.index).intersection(eq_all.index).intersection(csi.index)
    eq_strategy, eq_gq, eq_all, csi = (
        eq_strategy.reindex(common), eq_gq.reindex(common), eq_all.reindex(common), csi.reindex(common)
    )
    metrics = {
        "strategy": compute_performance_metrics(eq_strategy, csi, risk_free_rate=float(cfg["risk_free_rate"]), annual_turnover=turn_strategy),
        "csi300": compute_performance_metrics(csi, None, risk_free_rate=float(cfg["risk_free_rate"]), annual_turnover=0.0),
        "ref_universe_ew": compute_performance_metrics(eq_all, csi, risk_free_rate=float(cfg["risk_free_rate"]), annual_turnover=turn_all),
        "gq_universe_ew": compute_performance_metrics(eq_gq, csi, risk_free_rate=float(cfg["risk_free_rate"]), annual_turnover=turn_gq),
    }
    # Current holdings and target based on latest signal date (2026-12-21):
    # derive state by replaying schedule up to the last execution; latest signal's target uses same band rules.
    shares: dict[str, float] = {}
    cash = 1.0
    last_exec = max(strategy_schedule) if strategy_schedule else None
    if last_exec is not None:
        # Execute all scheduled rebalances from first_exec to last_exec; reuse engine logic by running only until last_exec.
        upto_calendar = [d for d in sim_calendar if d <= last_exec]
        # replay targets with the actual band logic; easiest: run _run_backtest on the truncated calendar.
        eq_trunc, _, reb_trunc, _ = _run_backtest(
            schedule={d: v for d, v in strategy_schedule.items() if d <= last_exec},
            mode="strategy",
            prices=close,
            calendar=upto_calendar,
            rule_cfg=rule_cfg,
            costs=costs,
        )
        # Recover weights by replaying _execute_rebalance (must track shares/cash again).
        shares, cash = {}, 1.0
        for day in upto_calendar:
            step = strategy_schedule.get(day)
            if step is not None:
                prices_today = close.loc[day]
                equity_pre = cash + sum(shares.get(s, 0.0) * float(prices_today.get(s, 0.0)) for s in shares)
                current_weights = {
                    s: (shares.get(s, 0.0) * float(prices_today.get(s, 0.0)) / equity_pre) if equity_pre > 0 else 0.0
                    for s in set(shares)
                }
                selected = step["selected"]
                n = len(selected)
                base = min(1.0 / max(n, 1), float(rule_cfg["max_single_weight"]))
                band_low = base * float(rule_cfg["hold_band_low"])
                band_high = base * float(rule_cfg["hold_band_high"])
                targets = {}
                for s in selected:
                    cw = current_weights.get(s, 0.0)
                    if s in shares:
                        if cw > band_high:
                            targets[s] = base
                        elif cw < band_low:
                            targets[s] = cw if float(step["prior20"].get(s, 0.0)) > float(rule_cfg["no_add_prior20_above"]) * 100.0 else base
                        else:
                            targets[s] = cw
                    else:
                        targets[s] = base
                shares, cash, _, _ = _execute_rebalance(
                    shares=shares, cash=cash, prices=prices_today, targets=targets,
                    commission_rate=costs["commission"], slippage_rate=costs["slippage"], stamp_rate=costs["stamp"],
                )
    # current weights at as_of
    day_now = common[-1]
    prices_now = close.loc[day_now]
    equity_now = cash + sum(shares.get(s, 0.0) * float(prices_now.get(s, 0.0)) for s in shares)
    current_weights = {
        s: round(shares.get(s, 0.0) * float(prices_now.get(s, 0.0)) / equity_now * 100.0, 2) if equity_now else 0.0
        for s in shares
    }
    # current signal target weights at as_of: selected current_signal; band based on current weights
    if current_signal is None:
        current_signal = signals_meta[-1]
    selected_now = current_signal["selected"]
    n = len(selected_now)
    base = min(1.0 / max(n, 1), float(rule_cfg["max_single_weight"]))
    band_low = base * float(rule_cfg["hold_band_low"])
    band_high = base * float(rule_cfg["hold_band_high"])
    targets_now: dict[str, float] = {}
    no_add_above = float(rule_cfg["no_add_prior20_above"]) * 100.0
    action_notes = {}
    for s in selected_now:
        cw = current_weights.get(s, 0.0) / 100.0
        if s in shares:
            if cw > band_high:
                targets_now[s] = base
                action_notes[s] = "权重高于持有带上沿：减至基准"
            elif cw < band_low:
                if float(current_signal["prior20"].get(s, 0.0)) > no_add_above:
                    targets_now[s] = cw
                    action_notes[s] = "低于持有带下沿但近20日涨幅过高：不追高"
                else:
                    targets_now[s] = base
                    action_notes[s] = "低于持有带下沿：补至基准"
            else:
                targets_now[s] = cw
                action_notes[s] = "在持有带内：不动"
        else:
            targets_now[s] = base
            action_notes[s] = "新入选：买入至基准"
    total_t = sum(targets_now.values())
    if total_t > 1:
        targets_now = {s: v / total_t for s, v in targets_now.items()}
    held_now = set(shares)
    selected_set = set(selected_now)
    current_signal_detail = []
    snap_now = _rank_scores(pit_snapshot(pit, current_signal["signal_date"]))
    for s in selected_now:
        row = snap_now.loc[s] if s in snap_now.index else None
        current_signal_detail.append(
            {
                "symbol": s,
                "name": names.get(s, s),
                "industry": industries.get(s, "未分类"),
                "gq_score": round(float(row["gq_score"]), 1) if row is not None else None,
                "growth_score": round(float(row["growth_score"]), 1) if row is not None else None,
                "quality_score": round(float(row["quality_score"]), 1) if row is not None else None,
                "revenue_yoy": round(float(row["YSTZ"]), 2) if row is not None else None,
                "net_profit_yoy": round(float(row["SJLTZ"]), 2) if row is not None else None,
                "roe_annualized": round(float(row["roe_annualized"]), 2) if row is not None else None,
                "gross_margin": round(float(row["XSMLL"]), 2) if row is not None else None,
                "ocf_to_profit": round(float(row["ocf_to_profit"]), 2) if row is not None and pd.notna(row["ocf_to_profit"]) else None,
                "prior20_pct": round(float(current_signal["prior20"].get(s, 0.0)), 2),
                "current_weight_pct": current_weights.get(s, 0.0),
                "target_weight_pct": round(targets_now.get(s, 0.0) * 100.0, 2),
                "is_held": s in held_now,
                "status": "新入选" if s not in held_now else action_notes.get(s, ""),
            }
        )
    exits = [
        {"symbol": s, "name": names.get(s, s), "current_weight_pct": current_weights.get(s, 0.0), "reason": "未进入本期信号/不再满足门槛或排名"}
        for s in sorted(held_now - selected_set)
    ]
    current_cash_target = round((1.0 - sum(targets_now.values())) * 100.0, 2)
    equity_rows = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "strategy": round(float(eq_strategy.loc[d]), 6),
            "csi300": round(float(csi.loc[d]), 6),
            "ref_universe_ew": round(float(eq_all.loc[d]), 6),
            "gq_universe_ew": round(float(eq_gq.loc[d]), 6),
        }
        for d in common
    ]
    payload = {
        "meta": {
            "title": "高增长高质量 · 参考调仓策略",
            "subtitle": "点时点（PIT）高增长高质量筛选 × 一舟轻渡_ 高成长价值先锋历史调仓规则",
            "as_of": as_of,
            "generated_at": now_iso(),
            "universe_note": "研究池 = 一舟轻渡_ 两个组合历史/当前出现过的85只A股（存在明显的参考池选择偏差，不是全市场策略）。",
            "disclaimer": "仅用于研究与策略验证，不构成投资建议、收益承诺或自动交易。",
        },
        "rules": {
            "universe_size": int(close.shape[1]),
            "high_growth": {"revenue_yoy_min": threshold_cfg["revenue_yoy_min"], "net_profit_yoy_min": threshold_cfg["net_profit_yoy_min"]},
            "high_quality": {"roe_min": threshold_cfg["roe_min"], "gross_margin_min": threshold_cfg["gross_margin_min"]},
            "ocf_to_profit_watch": threshold_cfg["ocf_to_profit_watch"],
            "top_n": top_n,
            "max_industry_names": max_industry,
            "max_single_weight": cfg["max_single_weight"],
            "hold_band": [cfg["hold_band_low"], cfg["hold_band_high"]],
            "no_add_prior20_above": cfg["no_add_prior20_above"],
            "min_amount_20d": min_amount,
            "costs_bps": cfg["costs"],
            "risk_free_rate": cfg["risk_free_rate"],
            "annual_turnover_definition": "Σ|交易额| / 调仓前平均权益 / 年数（含买卖双边）",
            "schedule": cfg.get("schedule_note", "月末最后交易日产生信号，下一交易日收盘执行"),
            "rules_summary": [
                "PIT筛选：只使用信号日之前已公告的最近一期财报（公告日 < 信号日）；高增长=营收同比≥15%且净利同比≥20%；高质量=ROE年化≥15%且毛利率≥20%。",
                "只从PIT双重达标（GQ）且20日估算日均成交额≥0.5亿元的股票中选；按成长质量分排序，取前10，同一行业最多3只。",
                "等权基准约10%/只，单只上限12%；若同一行业已有3只则跳过下一只。",
                "持有带：已有GQ持仓权重在基准的90%–110%内不动；高于上沿则减回基准（涨多兑现）；低于下沿则补至基准。",
                "不追高：若低于下沿但近20日涨幅>20%，不补仓；等回落后再评估。",
                "退出：不再进入Top10、或PIT不再为GQ、或流动性不达标 → 目标权重0；释放资金进入新入选GQ。",
                "月末信号、下一交易日收盘执行；成本按佣金2.5bp+滑点5bp（买卖）+印花税5bp（卖）；现金收益0；不做杠杆/做空、不自动下单。",
            ],
        },
        "metrics": to_native(metrics),
        "metrics_order": ["strategy", "csi300", "ref_universe_ew", "gq_universe_ew"],
        "equity": equity_rows,
        "current_signal": {
            "signal_date": current_signal["signal_date"],
            "execution": "下一交易日收盘（研究信号，非自动交易）",
            "selected": current_signal_detail,
            "exits": exits,
            "target_cash_pct": current_cash_target,
            "current_cash_pct": round(100.0 - sum(current_weights.values()), 2),
            "n_selected": len(selected_now),
        },
        "current_holdings": [
            {"symbol": s, "name": names.get(s, s), "weight_pct": w}
            for s, w in sorted(current_weights.items(), key=lambda kv: -kv[1])
        ],
        "rebalancing": rebalance_rows,
        "latest_signals": signals_meta[-6:],
        "limitations": [
            "样本/选择偏差：研究池是参考组合同期及当前出现过的85只股票，不是全市场；其过去被主理人选中本身可能包含幸存者/事后选择偏差。",
            "时间短：回测约2025-03至2026-12（约1.8年），覆盖科技/AI强市及2026年回撤，不能代表完整周期；结果对起点和参数敏感。",
            "点时点财务：仅用公告日早于信号日的最近一期累计同比/ROE；单季度年化ROE(×4/q)与累计同比受季节/低基数影响，未做分析师预期与业绩预告。",
            "未模拟涨跌停、停牌成交约束、整手、最低佣金、冲击成本；成交价用复权收盘价；换手/交易成本为近似。",
            "只做多头、不含ETF/港股/美股；行业分类用当前行业快照；排名按成长质量分，不含估值/动量因子。",
            "参考组合的「历史调仓规则」是我们对公开调仓记录的抽象与简化（小回撤加仓、涨多减仓、GQ核心持有），不是主理人真实策略的复刻；不能外推其未来收益。",
        ],
    }
    payload = to_native(payload)
    reports_dir = paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    write_json(reports_dir / "reference_strategy.json", payload)
    pd.DataFrame(equity_rows).to_csv(reports_dir / "reference_strategy_equity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [{**row} for row in current_signal_detail]
    ).to_csv(reports_dir / "reference_strategy_holdings.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trade_rows).to_csv(reports_dir / "reference_strategy_trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rebalance_rows).to_csv(reports_dir / "reference_strategy_rebalances.csv", index=False, encoding="utf-8-sig")
    return payload


def print_strategy_summary(payload: dict[str, Any]) -> None:
    print("=" * 78)
    print(payload["meta"]["title"])
    print("=" * 78)
    for key in payload["metrics_order"]:
        m = payload["metrics"][key]
        print(
            f"{key:<18} 总收益 {m['total_return']*100:8.2f}%  CAGR {m['cagr']*100:7.2f}%  "
            f"回撤 {m['max_drawdown']*100:7.2f}%  Sharpe {m['sharpe']:6.2f}  "
            f"年化换手 {m.get('annual_turnover') or 0:6.2f}"
            if m.get("total_return") is not None
            else f"{key:<18} —"
        )
    sig = payload["current_signal"]
    print(f"当前信号 {sig['signal_date']}：入选 {sig['n_selected']} 只；目标现金 {sig['target_cash_pct']:.2f}%")
    for h in payload["current_holdings"][:12]:
        print(f"  现持 {h['name']}({h['symbol']}) {h['weight_pct']:.2f}%")
    print("=" * 78)


def render_reference_strategy(
    payload: dict[str, Any], root: str | Path | None = None
) -> Path:
    settings = load_settings(root)
    paths = settings["paths"]
    template_path = paths.templates_dir / "reference_strategy.html.j2"
    if not template_path.exists():
        raise FileNotFoundError(f"缺少参考策略模板：{template_path}")
    env = Environment(loader=FileSystemLoader(str(paths.templates_dir)), autoescape=True)
    template = env.get_template("reference_strategy.html.j2")
    report_json = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    html = template.render(report_json=report_json)
    output = paths.reports_dir / "reference_strategy.html"
    output.write_text(html, encoding="utf-8")
    return output
