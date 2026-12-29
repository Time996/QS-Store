"""Rebuild equity from fills only and attribute net P&L to securities and entry liquidity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import DAILY, FIRST, REPORT, ROOT
from .book import last_dates
from .source import Market


def contribution(shares, old, factor_ratio, price, terminal, delta, traded, fees):
    """Change in marked position plus cash received, including fractional reinvestment."""
    if ((shares < 0).any() or (fees < 0).any() or
            not np.isfinite(factor_ratio).all() or (factor_ratio <= 0).any()):
        raise ValueError("Invalid inventory events")
    due = shares * factor_ratio
    count = np.floor(due).astype(np.int64)
    cash = (due - count) * old / factor_ratio - traded - fees
    count[terminal] = 0
    if (delta < -count).any() or np.any((delta != 0) & terminal):
        raise ArithmeticError("Invalid liquidation or settlement")
    end = count + delta
    pnl = end * price - shares * old + cash
    return end, cash, pnl


def audit(market, basic, curves, orders, capital=10_000_000., verified_values=None):
    if orders.duplicated(["model", "date", "sid"]).any():
        raise ValueError("Reused a fill clock")
    if verified_values is not None:
        keys = ["model","date","sid"]
        expected = orders.set_index(keys)[["filled","value","fee"]].sort_index()
        check = verified_values.set_index(keys)[expected.columns].sort_index()
        if (not check.index.equals(expected.index) or
                not np.allclose(expected.to_numpy(), check.to_numpy(), rtol=1.e-10, atol=1.e-6)):
            raise ArithmeticError("Child order totals disagree with parents")
    keys = pd.Index(sorted(curves.model.unique()))
    dates = market.dates[market.dates >= FIRST]
    shape = len(keys), len(market.symbols)
    units = np.zeros(shape, dtype=np.int64)
    cash = np.full(len(keys), capital)
    money = np.zeros(shape)
    invested = np.zeros(shape)
    turnover = np.zeros(shape)
    exit_day = last_dates(basic, market.symbols)
    fills = dict(tuple(orders.groupby("date", sort=False)))
    target = curves.pivot(index="date", columns="model", values="nav").reindex(index=dates, columns=keys)
    if not np.isfinite(target.to_numpy()).all() or not orders.date.isin(dates).all():
        raise ValueError("Non-common calendar")
    previous = np.zeros(shape[1])
    old_factor = np.ones(shape[1])
    max_diff = 0.
    rows = []
    for t, stamp in enumerate(market.dates):
        available = market.factor[t] > 0
        f = np.where(available, market.factor[t], old_factor)
        ratio = f / old_factor
        price = np.where(market.close[t] > 0, market.close[t], previous / ratio)
        old_factor = f
        if stamp < dates[0]:
            previous = price
            continue
        q = np.zeros(shape, dtype=np.int64)
        value = np.zeros(shape)
        fee = np.zeros(shape)
        if stamp in fills:
            day = fills[stamp]
            i, j = keys.get_indexer(day.model), day.sid.to_numpy()
            if i.min() < 0 or j.min() < 0 or j.max() >= shape[1]:
                raise ValueError("Unknown fill ID")
            q[i,j] = day.filled
            value[i,j] = day.value
            fee[i,j] = day.fee
            if verified_values is None and not np.allclose(day.value, day.filled * market.p1010[t,j], rtol=1.e-7, atol=1.e-4):
                raise ArithmeticError("Wrong trade clock")
        terminal = np.broadcast_to(exit_day <= np.datetime64(stamp, "D"), shape)
        units, change, pnl = contribution(units, previous, ratio, price, terminal, q, value, fee)
        cash += change.sum(axis=1)
        money += pnl
        invested += units * price
        turnover += abs(value)
        expected = target.loc[stamp].to_numpy()*capital
        balance = cash + (units * price).sum(axis=1)
        error = max(abs(balance - expected).max(), abs(capital+money.sum(axis=1)-expected).max())
        max_diff = max(max_diff, error)
        if error > .001 or (cash < -1e-6).any():
            raise ArithmeticError(f"Ledger mismatch {stamp} {error}")
        previous = price
    detail = []
    for i, name in enumerate(keys):
        picked = turnover[i] > 0
        pnl = money[i, picked]
        weights = invested[i, picked]
        gross_profit = np.maximum(pnl, 0).sum()
        row = dict(model=name, names=picked.sum(), profitable=(pnl>0).sum(), pnl=pnl.sum(),
                   gross_profit=gross_profit, gross_loss=pnl.sum()-gross_profit,
                   avg_effective_names=weights.sum()**2/np.sum(weights**2), max_error=max_diff)
        for n in (1, 5, 10, 20):
            best = np.sort(pnl)[-n:].sum()
            row[f"best{n}_fraction"] = best/gross_profit if gross_profit else np.nan
            row[f"net_without{n}"] = (pnl.sum()-best)/capital
        rows.append(row)
        detail.append(pd.DataFrame(dict(model=name, symbol=market.symbols[picked], net_yuan=pnl,
                                        mean_capital=weights/len(dates), traded_yuan=turnover[i,picked])))
    return pd.DataFrame(rows), pd.concat(detail, ignore_index=True)


def liquidity(market, fills, raw):
    """Decision-time size and amount ranks for purchases only."""
    buys = fills[fills.value > 0].copy()
    buys["t"] = market.dates.get_indexer(buys.date)
    data = buys.merge(raw[["t", "sid", "size", "adv"]], on=["t", "sid"], how="left", validate="many_to_one")
    if data["size"].isna().any():
        raise ValueError("Purchase outside the eligible decision universe")
    data["small"] = data["size"] < -.4
    data["thin"] = data.adv < 1.e8
    result = []
    for name, g in data.groupby("model", sort=True):
        weights = g.value / g.value.sum()
        result.append(dict(model=name, small_fraction=weights @ g.small, below_100m=weights @ g.thin,
                           median_adv=g.adv.median(), median_size_pct=(g["size"].median()+1)*.5,
                           p95_buy_fraction=np.quantile(g.value/g.adv, .95), max_buy_fraction=(g.value/g.adv).max()))
    return pd.DataFrame(result)


def run(root, daily, report):
    market = Market(root)
    paths = pd.read_parquet(root/"portfolio.parquet", filters=[("scenario","==","regular")])
    trades = pd.read_parquet(root/"transactions.parquet")
    basic = pd.read_parquet(daily/"stock_basic.parquet")
    summary, detail = audit(market, basic, paths, trades)
    raw = pd.read_parquet(root/"scored.parquet", columns=["t","sid","size","adv"])
    result = summary.merge(liquidity(market,trades,raw), on="model", validate="one_to_one")
    result.to_csv(report/"contributions.csv", index=False, float_format="%.10f")
    detail.to_parquet(root/"contributions.parquet", index=False)
    print(result.query("model in ['fusion','network','equal','larger','liquid']")[
        ["model","names","profitable","net_without10","small_fraction","below_100m","max_error"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.root, args.daily, args.report)
