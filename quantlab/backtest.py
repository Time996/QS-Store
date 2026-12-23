from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .config import normalize_symbol
from .utils import finite_or_none


def weekly_signal_dates(
    dates: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp
) -> list[pd.Timestamp]:
    """Last trading date of each ISO week within [start, end]."""
    subset = pd.DatetimeIndex(dates[(dates >= start) & (dates <= end)]).sort_values()
    if len(subset) == 0:
        return []
    periods = subset.to_period("W-FRI")
    frame = pd.DataFrame({"date": subset, "week": periods})
    last = frame.groupby("week", sort=True)["date"].max()
    return [pd.Timestamp(d) for d in last.tolist()]


def _clean_metrics(values: dict[str, Any]) -> dict[str, float | None]:
    return {key: finite_or_none(value) for key, value in values.items()}


def compute_performance_metrics(
    equity: pd.Series,
    benchmark: pd.Series | None = None,
    *,
    risk_free_rate: float = 0.015,
    annual_turnover: float | None = None,
) -> dict[str, float | None]:
    """Compute performance and risk metrics from a close-to-close equity curve.

    Input equity should start near 1.0. Returns are simple daily returns; rf is
    converted to a daily rate by dividing by 252.
    """
    eq = pd.to_numeric(equity, errors="coerce").dropna().astype(float)
    result: dict[str, float | None] = {
        "total_return": None,
        "cagr": None,
        "ann_vol": None,
        "sharpe": None,
        "sortino": None,
        "max_drawdown": None,
        "calmar": None,
        "beta": None,
        "alpha": None,
        "tracking_error": None,
        "information_ratio": None,
        "var95": None,
        "cvar95": None,
        "monthly_win_rate": None,
        "annual_turnover": annual_turnover,
    }
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return _clean_metrics(result)
    ret = eq.pct_change().dropna()
    n = len(ret)
    years = n / 252.0
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 and eq.iloc[-1] > 0 else None
    vol = float(ret.std(ddof=1) * math.sqrt(252)) if n > 1 else None
    rf_daily = risk_free_rate / 252.0
    excess = ret - rf_daily
    sharpe = (
        float(excess.mean() / ret.std(ddof=1) * math.sqrt(252))
        if n > 1 and ret.std(ddof=1) > 0
        else None
    )
    downside_series = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_annual = float(np.sqrt(np.mean(np.square(downside_series))) * math.sqrt(252))
    sortino = (
        float(excess.mean() * 252.0 / downside_annual)
        if downside_annual > 1e-12
        else None
    )
    dd = eq / eq.cummax() - 1.0
    max_drawdown = float(dd.min())
    calmar = (
        float(cagr / abs(max_drawdown))
        if cagr is not None and max_drawdown < -1e-12
        else None
    )
    q05 = float(ret.quantile(0.05))
    var95 = float(-q05)
    tail = ret[ret <= q05]
    cvar95 = float(-tail.mean()) if len(tail) else None
    month_end = eq.resample("ME").last().dropna()
    if len(month_end):
        monthly_returns = month_end.pct_change()
        monthly_returns.iloc[0] = month_end.iloc[0] / eq.iloc[0] - 1.0
        monthly_returns = monthly_returns.replace([np.inf, -np.inf], np.nan).dropna()
        monthly_win_rate = (
            float((monthly_returns > 0).mean()) if len(monthly_returns) else None
        )
    else:
        monthly_win_rate = None

    result.update(
        {
            "total_return": total_return,
            "cagr": cagr,
            "ann_vol": vol,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_drawdown,
            "calmar": calmar,
            "var95": var95,
            "cvar95": cvar95,
            "monthly_win_rate": monthly_win_rate,
        }
    )

    if benchmark is not None:
        bench = pd.to_numeric(benchmark, errors="coerce").reindex(eq.index).ffill().dropna()
        common = eq.index.intersection(bench.index)
        if len(common) > 2:
            aligned_ret = eq.loc[common].pct_change().dropna()
            bench_ret = bench.loc[common].pct_change().reindex(aligned_ret.index).dropna()
            joined = pd.concat(
                [aligned_ret.rename("s"), bench_ret.rename("b")], axis=1
            ).dropna()
            if len(joined) > 2:
                s = joined["s"]
                b = joined["b"]
                var_b = float(b.var(ddof=1))
                beta = float(s.cov(b) / var_b) if var_b > 1e-16 else None
                alpha = None
                if beta is not None:
                    alpha = float(
                        (s.mean() - rf_daily - beta * (b.mean() - rf_daily)) * 252.0
                    )
                active = s - b
                te = float(active.std(ddof=1) * math.sqrt(252))
                ir = (
                    float(active.mean() * 252.0 / te)
                    if te > 1e-12
                    else None
                )
                result.update(
                    {
                        "beta": beta,
                        "alpha": alpha,
                        "tracking_error": te,
                        "information_ratio": ir,
                    }
                )

    return _clean_metrics(result)


def _period_window(series: pd.Series, period_dates: pd.DatetimeIndex) -> pd.Series:
    """Return period values plus the prior close as base so the first-day return is included.

    For the first period (or a period starting at the first data point) there is no
    prior close, so the window starts at the period's first date.
    """
    start, end = period_dates[0], period_dates[-1]
    before = series.index[series.index < start]
    if len(before):
        start = before[-1]
    return series.loc[start:end]


def _slice_metrics(
    equity: pd.Series,
    benchmark: pd.Series,
    period_dates: pd.DatetimeIndex,
    rebalance_log: pd.DataFrame,
    *,
    risk_free_rate: float,
) -> dict[str, float | None]:
    """Metrics on a period, including the boundary-day return via the prior close base."""
    eq = _period_window(equity.dropna().astype(float), period_dates).dropna()
    if len(eq) < 2:
        return compute_performance_metrics(eq, benchmark, risk_free_rate=risk_free_rate)
    eq_rebased = eq / eq.iloc[0]
    bench_slice = _period_window(benchmark, period_dates).reindex(eq.index).ffill().dropna()
    bench_rebased = (
        bench_slice / bench_slice.iloc[0] if len(bench_slice) else bench_slice
    )
    if len(rebalance_log):
        log_slice = rebalance_log.loc[
            (rebalance_log["date"] >= period_dates[0])
            & (rebalance_log["date"] <= period_dates[-1])
        ]
        # turnover is traded notional / pre-trade equity, so it is scale-free and
        # directly comparable to the normalized equity curve used here.
        turnover_sum = float(log_slice["turnover"].fillna(0.0).sum()) if len(log_slice) else 0.0
    else:
        turnover_sum = 0.0
    years = max((len(eq) - 1) / 252.0, 1e-9)
    annual_turnover = float(turnover_sum / years)
    return compute_performance_metrics(
        eq_rebased,
        bench_rebased if len(bench_rebased) else None,
        risk_free_rate=risk_free_rate,
        annual_turnover=annual_turnover,
    )


def _yearly_returns(
    equity: pd.Series, benchmark: pd.Series
) -> list[dict[str, Any]]:
    ret_s = equity.pct_change().fillna(0.0)
    ret_b = benchmark.reindex(equity.index).ffill().pct_change().fillna(0.0)
    rows: list[dict[str, Any]] = []
    for year in sorted(set(equity.index.year)):
        eq_year = equity[equity.index.year == year]
        b_year = benchmark.reindex(equity.index).ffill()[equity.index.year == year]
        r_s = float((1.0 + ret_s[ret_s.index.year == year]).prod() - 1.0)
        r_b = float((1.0 + ret_b[ret_b.index.year == year]).prod() - 1.0)
        dd = float((eq_year / eq_year.cummax() - 1.0).min())
        rows.append(
            {
                "year": int(year),
                "strategy": finite_or_none(r_s),
                "benchmark": finite_or_none(r_b),
                "excess": finite_or_none(r_s - r_b),
                "max_drawdown": finite_or_none(dd),
            }
        )
    return rows


def _monthly_returns(
    equity: pd.Series, benchmark: pd.Series
) -> list[dict[str, Any]]:
    frame = pd.DataFrame(
        {"strategy": equity, "benchmark": benchmark.reindex(equity.index).ffill()}
    )
    ends = frame.resample("ME").last().dropna(how="all")
    rets = ends.pct_change()
    if len(ends):
        rets.iloc[0] = ends.iloc[0] / frame.ffill().iloc[0] - 1.0
    rows: list[dict[str, Any]] = []
    for stamp, row in rets.iterrows():
        rows.append(
            {
                "month": stamp.strftime("%Y-%m"),
                "strategy": finite_or_none(row["strategy"]),
                "benchmark": finite_or_none(row["benchmark"]),
            }
        )
    return rows


def _benchmark_series(model, sim_dates: pd.DatetimeIndex) -> pd.Series:
    benchmark = model.universe.get("benchmark", {})
    symbol = str(benchmark.get("symbol", "510300")).zfill(6)
    if symbol in model.close_raw.columns:
        raw = model.close[symbol].reindex(model.dates).ffill()
    else:
        index_code = normalize_symbol(model.universe.get("regime_index", "000300"))
        raw = model.index_close[index_code].ffill()
    raw = raw.reindex(sim_dates).ffill()
    if raw.notna().any():
        first = raw.first_valid_index()
        raw = raw.bfill()
        if first is not None:
            raw = raw / raw.loc[first]
    return raw.astype(float)


def run_backtest(
    model,
    strategy_key: str,
    strategy_cfg: dict[str, Any],
    backtest_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Weekly signal → next-trading-day close execution, cash + fractional shares.

    All signals use panel values known at signal-date close. Fundamentals require
    ``notice_date < signal_date`` and valuation uses same-day closes. Execution is
    deliberately delayed to the next trading day's close so that no return on the
    signal date or overnight gap is captured by the signal.
    """
    asset_type = strategy_cfg["asset_type"]
    cols = list(model.asset_symbols[asset_type])
    start_ts = pd.Timestamp(backtest_cfg["start_date"])
    end_ts = pd.Timestamp(backtest_cfg.get("end_date") or model.latest_date)
    end_ts = min(end_ts, model.latest_date)
    sim_dates = pd.DatetimeIndex(
        model.dates[(model.dates >= start_ts) & (model.dates <= end_ts)]
    )
    if len(sim_dates) < 20:
        raise ValueError(f"回测区间交易日过少：{strategy_key} {start_ts.date()}~{end_ts.date()}")
    signals = weekly_signal_dates(model.dates, start_ts, end_ts)
    all_dates = list(model.dates)
    date_to_next = {
        all_dates[i]: all_dates[i + 1] for i in range(len(all_dates) - 1)
    }

    targets: dict[pd.Timestamp, tuple[pd.Series, dict[str, Any], pd.Timestamp]] = {}
    for signal_date in signals:
        execution_date = date_to_next.get(signal_date)
        if execution_date is None or execution_date > end_ts:
            continue
        weights, meta = model.target_weights(signal_date, strategy_cfg)
        targets[pd.Timestamp(execution_date)] = (
            weights.reindex(cols).fillna(0.0),
            meta,
            pd.Timestamp(signal_date),
        )

    initial_capital = float(backtest_cfg.get("initial_capital", 1_000_000))
    commission_bps = float(backtest_cfg.get("commission_bps", 2.5))
    slippage_bps = float(backtest_cfg.get("slippage_bps", 5.0))
    stamp_bps = float(backtest_cfg.get("stock_stamp_duty_bps_sell", 5.0))
    rf = float(backtest_cfg.get("risk_free_rate", 0.015))
    mark_prices = model.close[cols].ffill()
    raw_prices = model.close_raw[cols]

    shares_held = pd.Series(0.0, index=cols, dtype=float)
    cash = initial_capital
    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    rebalance_rows: list[dict[str, Any]] = []
    total_traded = 0.0
    total_cost = 0.0
    last_meta: dict[str, Any] = {}
    last_signal_date: str | None = None

    for current_date in sim_dates:
        marks = mark_prices.loc[current_date].reindex(cols).fillna(0.0)
        old_values = shares_held * marks
        equity_pre = float(cash + old_values.sum())

        if current_date in targets:
            target_weights, meta, signal_date = targets[current_date]
            # Do not buy names that are not traded on the execution date.
            tradable = raw_prices.loc[current_date].reindex(cols).notna()
            target_weights = target_weights.where(tradable, 0.0).astype(float)
            target_value_pre = target_weights * equity_pre
            sells = (old_values - target_value_pre).clip(lower=0.0)
            buys = (target_value_pre - old_values).clip(lower=0.0)
            trade_values = sells + buys
            commission_and_slip = trade_values * (
                (commission_bps + slippage_bps) / 10000.0
            )
            if asset_type == "stock":
                stamp = sells * (stamp_bps / 10000.0)
            else:
                stamp = pd.Series(0.0, index=cols)
            cost_by_symbol = commission_and_slip + stamp
            rebalance_cost = float(cost_by_symbol.sum())
            total_cost += rebalance_cost
            equity_post = equity_pre - rebalance_cost
            investable = target_weights.sum()
            if investable > 1.0 + 1e-9:
                target_weights = target_weights / investable
            new_shares = pd.Series(0.0, index=cols, dtype=float)
            for symbol in cols:
                if target_weights[symbol] > 0 and marks[symbol] > 0:
                    new_shares[symbol] = (
                        target_weights[symbol] * equity_post / marks[symbol]
                    )
            shares_held = new_shares
            cash = float(equity_post - float((shares_held * marks).sum()))
            equity = cash + float((shares_held * marks).sum())
            traded_notional = float(trade_values.sum())
            total_traded += traded_notional
            rebalance_rows.append(
                {
                    "date": current_date,
                    "signal_date": signal_date,
                    "regime": meta.get("regime_label_cn", ""),
                    "regime_score": finite_or_none(meta.get("regime_score")),
                    "risk_budget_exposure": finite_or_none(
                        meta.get("risk_budget_exposure")
                    ),
                    "invested_weight": finite_or_none(float(target_weights.sum())),
                    "cash_weight": finite_or_none(1.0 - float(target_weights.sum())),
                    "turnover": finite_or_none(
                        traded_notional / equity_pre if equity_pre > 0 else None
                    ),
                    "cost": finite_or_none(rebalance_cost),
                    "trade_value": finite_or_none(traded_notional),
                    "equity": finite_or_none(equity),
                }
            )
            for symbol in cols:
                old_value = float(old_values[symbol])
                target_value = float(target_value_pre[symbol])
                delta_value = target_value - old_value
                if abs(delta_value) <= max(1.0, equity_pre * 1e-7):
                    continue
                price = float(marks[symbol])
                if price <= 0:
                    continue
                trade_rows.append(
                    {
                        "date": current_date,
                        "signal_date": signal_date,
                        "symbol": symbol,
                        "name": str(model.instruments.loc[symbol, "name"]),
                        "asset_type": asset_type,
                        "side": "buy" if delta_value > 0 else "sell",
                        "old_weight": finite_or_none(
                            old_value / equity_pre if equity_pre > 0 else None
                        ),
                        "new_weight": finite_or_none(float(target_weights[symbol])),
                        "delta": finite_or_none(
                            delta_value / equity_pre if equity_pre > 0 else None
                        ),
                        "price": finite_or_none(price),
                        "trade_value": finite_or_none(abs(delta_value)),
                        "cost": finite_or_none(float(cost_by_symbol[symbol])),
                    }
                )
            last_meta = {
                **meta,
                "execution_date": current_date.strftime("%Y-%m-%d"),
                "signal_date": signal_date.strftime("%Y-%m-%d"),
                "turnover": finite_or_none(
                    traded_notional / equity_pre if equity_pre > 0 else None
                ),
                "cost": finite_or_none(rebalance_cost),
            }
            last_signal_date = signal_date.strftime("%Y-%m-%d")
        else:
            equity = equity_pre

        regime_row = model.regime.loc[current_date]
        holding_values = shares_held * marks
        exposure = float(holding_values.sum() / equity) if equity > 0 else 0.0
        equity_rows.append(
            {
                "date": current_date,
                "equity": float(equity),
                "exposure": finite_or_none(exposure),
                "regime": str(regime_row.get("label_cn", "")),
                "regime_score": finite_or_none(regime_row.get("score")),
            }
        )

    equity_frame = pd.DataFrame(equity_rows).set_index("date")
    strategy_equity = (equity_frame["equity"] / initial_capital).astype(float)
    benchmark_equity = _benchmark_series(model, sim_dates)
    equity_frame["strategy"] = strategy_equity
    equity_frame["benchmark"] = benchmark_equity
    equity_frame["drawdown"] = strategy_equity / strategy_equity.cummax() - 1.0
    rebalance_frame = pd.DataFrame(rebalance_rows)
    trades_frame = pd.DataFrame(trade_rows)

    oos_start = pd.Timestamp(backtest_cfg.get("out_of_sample_start", "2024-01-01"))
    periods: dict[str, pd.DatetimeIndex] = {"full": sim_dates}
    in_sample = pd.DatetimeIndex(sim_dates[sim_dates < oos_start])
    out_sample = pd.DatetimeIndex(sim_dates[sim_dates >= oos_start])
    if len(in_sample) >= 2:
        periods["in_sample"] = in_sample
    if len(out_sample) >= 2:
        periods["out_of_sample"] = out_sample

    metrics: dict[str, dict[str, Any]] = {}
    benchmark_metrics: dict[str, dict[str, Any]] = {}
    for name, dates in periods.items():
        metrics[name] = _slice_metrics(
            strategy_equity,
            benchmark_equity,
            dates,
            rebalance_frame,
            risk_free_rate=rf,
        )
        bench_window = _period_window(benchmark_equity, dates).dropna()
        benchmark_metrics[name] = compute_performance_metrics(
            bench_window / bench_window.iloc[0],
            None,
            risk_free_rate=rf,
            annual_turnover=0.0,
        )

    year_rows = _yearly_returns(strategy_equity, benchmark_equity)
    month_rows = _monthly_returns(strategy_equity, benchmark_equity)
    equity_out = [
        {
            "date": stamp.strftime("%Y-%m-%d"),
            "strategy": finite_or_none(row["strategy"]),
            "benchmark": finite_or_none(row["benchmark"]),
            "drawdown": finite_or_none(row["drawdown"]),
            "exposure": finite_or_none(row["exposure"]),
            "regime": row["regime"],
        }
        for stamp, row in equity_frame.iterrows()
    ]
    trades_out = [
        {
            **{
                key: (value.strftime("%Y-%m-%d") if isinstance(value, pd.Timestamp) else value)
                for key, value in row.items()
            }
        }
        for row in trade_rows
    ]
    # Convert pandas/numpy scalars in trade rows into strict JSON-safe values.
    from .utils import to_native

    trades_out = to_native(trades_out)

    final_date = sim_dates[-1]
    final_values = shares_held * mark_prices.loc[final_date].fillna(0.0)
    final_equity = float(cash + final_values.sum())
    latest_holdings = [
        {
            "symbol": symbol,
            "name": str(model.instruments.loc[symbol, "name"]),
            "group": str(model.instruments.loc[symbol, "sector"]),
            "weight": finite_or_none(float(final_values[symbol] / final_equity))
            if final_equity > 0
            else None,
            "composite": finite_or_none(
                model.composite_scores[asset_type].at[final_date, symbol]
            ),
        }
        for symbol in cols
        if final_values[symbol] > 1e-6
    ]
    latest_holdings.sort(key=lambda row: -(row["weight"] or 0.0))

    return {
        "key": strategy_key,
        "label": strategy_cfg.get("label", strategy_key),
        "asset_type": asset_type,
        "config": {
            "top_n": int(strategy_cfg.get("top_n", 5)),
            "min_score": float(strategy_cfg.get("min_score", 60)),
            "max_weight": float(strategy_cfg.get("max_weight", 0.25)),
            "weighting": strategy_cfg.get("weighting", "equal"),
            "start_date": sim_dates[0].strftime("%Y-%m-%d"),
            "end_date": sim_dates[-1].strftime("%Y-%m-%d"),
            "out_of_sample_start": oos_start.strftime("%Y-%m-%d"),
            "initial_capital": initial_capital,
            "commission_bps": commission_bps,
            "slippage_bps": slippage_bps,
            "stock_stamp_duty_bps_sell": stamp_bps,
            "risk_free_rate": rf,
        },
        "metrics": metrics,
        "benchmark_metrics": benchmark_metrics,
        "yearly": year_rows,
        "monthly": month_rows,
        "equity": equity_out,
        "trades": trades_out,
        "latest_holdings": latest_holdings,
        "latest_meta": to_native(last_meta),
        "rebalances": [
            to_native(
                {
                    **row,
                    "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                    "signal_date": pd.Timestamp(row["signal_date"]).strftime("%Y-%m-%d"),
                }
            )
            for row in rebalance_rows
        ],
        "summary": {
            "rebalances": len(rebalance_rows),
            "trades": len(trade_rows),
            "total_traded": finite_or_none(total_traded),
            "total_cost": finite_or_none(total_cost),
            "cost_to_initial_capital": finite_or_none(total_cost / initial_capital),
            "last_signal_date": last_signal_date,
            "cash": finite_or_none(cash),
            "final_equity": finite_or_none(final_equity),
        },
    }
