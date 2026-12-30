"""Measure transport from market ranks to one-stock decisions with matched start dates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..brokerage import effective
from ..intraday import CORE
from ..intraday.sources import digest
from . import DAILY, REPORT, ROOT
from .accounts import METHODS, Accounts, allocation
from .book import sessions
from .predictive import panel
from .signals import clocks
from .source import Market

FOCUS = ["SZ" + k for k in CORE]


def matched(summary, threshold):
    data = summary.loc[summary.days >= threshold]
    half = data.loc[data.method == "half"].set_index("symbol")
    rows = []
    for method, f in data.groupby("method", sort=False):
        sub = f.set_index("symbol")
        if not sub.index.equals(half.index) or not sub.days.equals(half.days):
            raise ValueError("Mismatched single-stock dates")
        gap = (sub.sharpe - half.sharpe).dropna()
        rows.append(dict(minimum=threshold, method=method, names=len(sub), finite=len(gap),
                         median_sharpe=sub.sharpe.median(), median_gap=gap.median(),
                         improve=(gap>0).mean(), net_positive=(sub.net>0).mean(),
                         beat_net=(sub.net>half.net).mean(), drawdown=sub.drawdown.median(),
                         exposure=sub.exposure.median(), median_net=sub.net.median(),
                         lower=gap.quantile(.25), upper=gap.quantile(.75),
                         sharpe_one=(sub.sharpe.dropna()>=1).mean(),
                         meets=((sub.sharpe >= 1.5) & (sub.drawdown >= -.2)).sum()))
    return pd.DataFrame(rows)


def observed_events(frame, value, previous, stamp, focus_ids):
    """Actual position changes exceeding 10 percentage points of previous wealth."""
    ids = frame.sid.to_numpy(dtype=int)
    idx = METHODS.index("fusion")
    trades = value[idx, ids] / previous[idx, ids]
    result = []
    for h in (5,20):
        y = frame[f"r{h}"].to_numpy(dtype=float)
        valid = np.isfinite(y) & ~frame.blocked.to_numpy()
        if not valid.any():
            continue
        mean = np.nanmean(y)
        for j in np.flatnonzero(valid & np.isin(ids, focus_ids)):
            direction = "buy" if trades[j] >= .1 else ("sell" if trades[j] <= -.1 else "hold")
            result.append(dict(date=stamp, sid=int(ids[j]), horizon=h, action=direction, underlying=y[j],
                               relative=y[j]-mean, constrained=bool(frame[f"limited{h}"].iloc[j])))
    return result


def event_summary(events, symbols):
    data = pd.DataFrame(events)
    data["symbol"] = symbols[data.sid.to_numpy()]
    data["up"] = data.underlying > 0
    data["down"] = data.underlying < 0
    data["beat"] = data.relative > 0
    result = data.groupby(["symbol", "horizon", "action"]).agg(
        n=("date","size"), up=("up","mean"), down=("down","mean"), mean=("underlying","mean"),
        median=("underlying","median"), relative=("relative","mean"), beat=("beat","mean"),
        constrained=("constrained","sum"))
    return result.reset_index()


def scorecard(scores, m, summary, *, extra=()):
    """Per-security sample coverage and forward tests. Latest observations stay local."""
    wk = ~m.dates.to_period("W-FRI").duplicated()
    scheduled = scores[wk[scores.t.to_numpy()]].copy()
    scheduled["date"] = m.dates[scheduled.t]
    scheduled["symbol"] = m.symbols[scheduled.sid]
    info = scheduled.groupby("symbol").agg(first=("date","min"), last=("date","max"),
                                           signals=("t","count"), complete=("r20","count"))
    eligible = scheduled[scheduled.r20.notna() & ~scheduled.blocked].copy()
    eligible["excess"] = eligible.r20 - eligible.groupby("t").r20.transform("mean")
    for key, group in (("high", eligible[eligible.fusion >= .6]), ("low", eligible[eligible.fusion <= -.6])):
        stats = group.groupby("symbol").agg(n=("t","count"), change=("r20","mean"), excess=("excess","mean"))
        info = info.join(stats.add_prefix(key + "_"))
    for key in ("fusion", "half", "trim", "network", *extra):
        cols = ["sharpe", "net", "drawdown", "exposure", "buys", "sells"]
        part = summary[summary.method == key].set_index("symbol")[cols]
        info = info.join(part.add_prefix(key + "_"))
    info["sharpe_gap"] = info.fusion_sharpe - info.half_sharpe
    latest = scores.loc[scores.t == len(m.dates)-1].copy()
    latest["symbol"] = m.symbols[latest.sid]
    columns = ["fusion","network","tree","daily",*extra]
    for key in columns:
        latest[key] = (latest[key] + 1.) * 50.
    recent = latest.set_index("symbol")[columns].add_suffix("_percentile")
    result = info.join(recent, how="outer")
    result["asof"] = m.dates[-1]
    return result.sort_index()


def run(root, daily, report, volume=None, prefix="stock", *, scores=None, extra=(), tariff=None):
    m = Market(root)
    basic = daily / "stock_basic.parquet"
    meta = json.loads((root / "calendar.json").read_text(encoding="utf8"))
    if digest(basic) != meta["daily"]["stock_basic"]:
        raise ValueError("Different listing table")
    if scores is None:
        scores = panel(root, m)
    if scores.duplicated(["t", "sid"]).any():
        raise ValueError("Ambiguous weekly scores")
    schedule = clocks(m.dates)
    weeks = set(schedule.loc[schedule.week, "t"])
    dates = {k:f for k, f in scores.groupby("t", sort=True) if k in weeks}
    methods = METHODS + extra
    bank = Accounts(len(m.symbols), strategies=len(methods))
    base = bank.cfg
    state = np.zeros(len(m.symbols), bool)
    focus_ids = m.symbols.get_indexer(FOCUS)
    if min(focus_ids) < 0:
        raise ValueError("Missing core stock")
    history, events = [], []
    for t, day in sessions(m, basic):
        if tariff is not None:
            bank.cfg = effective(base, day.date, tariff)
        goal = None
        if t in weeks:
            goal, state = allocation(dates[t], len(m.symbols), state, extra=extra)
        previous = bank.nav
        qty, value, ret = bank.step(day, goal, volume=None if volume is None else volume(t))
        if goal is not None:
            events.extend(observed_events(dates[t], value, previous, day.date, focus_ids))
        for j in focus_ids:
            if not bank.days[j]:
                continue
            for k, method in enumerate(methods):
                history.append((day.date, m.symbols[j], method, ret[k,j], bank.nav[k,j]/bank.cfg.capital,
                                1-bank.cash[k,j]/bank.nav[k,j], qty[k,j]))
    table = bank.summary(m.symbols, methods)
    detail = pd.DataFrame(history, columns=["date","symbol","method","ret","nav","exposure","fill"])
    if table.duplicated(["symbol", "method"]).any():
        raise ValueError("Repeated account")
    report.mkdir(parents=True, exist_ok=True)
    core = table[table.symbol.isin(FOCUS)].copy()
    full = len(m.dates) - min(dates)
    result = pd.concat([matched(table, n) for n in (1, 252, 756, 1260, full)], ignore_index=True)
    for name, data in (("universe", result), ("core", core), ("events", event_summary(events,m.symbols))):
        data.to_csv(report / f"{prefix}_{name}.csv", index=False, float_format="%.8f")
    table.to_parquet(root / f"{prefix}_accounts.parquet", index=False)
    detail.to_parquet(root / f"{prefix}_core.parquet", index=False)
    scorecard(scores, m, table, extra=extra).to_parquet(root / f"{prefix}_scorecard.parquet")
    print(result.query("minimum==756")[["method","names","finite","median_sharpe","median_gap",
                                       "improve","drawdown","exposure"]].round(4).to_string(index=False))
    print(core[core.symbol == "SZ002130"][["method","days","sharpe","net","drawdown","exposure"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--capacity", type=Path, help="Use conservative volume at 10:10, capped at 5 percent")
    args = p.parse_args()
    if args.capacity:
        from .windows import Windows
        ticks = Windows(Market(args.root), args.capacity)
        run(args.root, args.daily, args.report, volume=ticks.volume, prefix="stock_volume")
    else:
        run(args.root, args.daily, args.report)
