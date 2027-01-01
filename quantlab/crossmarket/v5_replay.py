"""Compare the ten fixed v5 paths with equal names and exposure-matched benchmarks."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday import ROOT as MINUTES
from ..intraday.focus_windows import FOLDER, DEFAULT
from ..intraday.sources import digest
from ..signal_quality import sharpe
from ..timing.evaluate import drawdown
from . import DAILY, REPORT, ROOT
from .capacity import rates
from .focus_tape import load
from .index_review import paired
from .portfolio import statistics
from .source import Market
from .v5_calendar import FIRST, LAST, ends, load_plan
from .v5_cash import directions, marks, replay


def index_returns(path, dates):
    f = pd.read_parquet(path, columns=["index_code", "date", "close"],
                        filters=[("index_code", "=", "000300")])
    g = f.assign(date=pd.to_datetime(f.date)).set_index("date").close
    expected = dates[(dates >= FIRST) & (dates <= LAST)]
    px = g.reindex(expected)
    if len(px) < 2 or not np.isfinite(px).all() or (px <= 0).any():
        raise ValueError("Missing index close on a funded day")
    return px.pct_change(fill_method=None).iloc[1:]


def annual(r):
    return float(np.expm1(np.log1p(np.asarray(r)).mean()*252))


def reference(r, exposure):
    if (not r.index.equals(exposure.index) or not np.isfinite(r).all()
            or not exposure.between(0., 1.).all()):
        raise ValueError("Exposure and benchmark must have the same days")
    # Descriptive, ex post, constant over the whole comparison.
    return r * exposure.mean()


def details(curve, b):
    r = curve.ret
    if not r.index.equals(b.index) or not (np.isfinite(r).all() and np.isfinite(b).all()):
        raise ValueError("Unpaired date")
    stats = statistics(curve)
    return dict(**stats, **rates(curve), equal_exposure_annual=annual(b),
                equal_exposure_sharpe=float(sharpe(b)), equal_exposure_mdd=drawdown(b),
                net_excess=stats["annual"]-annual(b), sharpe_excess=stats["sharpe"]-float(sharpe(b)),
                without_2024=annual(r[r.index.year != 2024]), recent=annual(r[r.index.year >= 2025]),
                calendar_annual=float(np.expm1(np.log1p(r).sum()*12/r.index.to_period("M").nunique())))


def evaluate(paths, trades, prices, index, *, draws=2999):
    rows, actions, years, pairs = [], [], [], []
    for key, curve in paths.items():
        model, scenario = key
        tag = dict(model=model, scenario=scenario)
        b = reference(index, curve.exposure)
        rows.append(dict(**tag, first=curve.index[0], last=curve.index[-1], **details(curve, b)))
        for h in (5, 20):
            actions.extend(dict(**tag, **action) for action in directions(curve, trades[key], prices, h))
        if scenario != "standard":
            continue
        pairs.append((model, "matched_hs300", curve.ret, b))
        for year, g in curve.groupby(curve.index.year):
            ref = b.loc[g.index]
            years.append(dict(model=model, year=year, first=g.index[0], last=g.index[-1],
                              days=len(g), total=float((1.+g.ret).prod()-1), drawdown=drawdown(g.ret),
                              exposure=g.exposure.mean(), turnover=g.turnover.sum(), fees=g.fee.sum(),
                              ref_total=float((1.+ref).prod()-1.)))
    return dict(results=pd.DataFrame(rows), years=pd.DataFrame(years),
                actions=pd.DataFrame(actions), pairs=paired(pairs, trials=draws))


def run(root, daily, minutes, folder, report, daily_paths=None):
    market = Market(root)
    stamp = market.verify()
    for name in ("stock_basic", "index_daily"):
        if digest(daily / (name+".parquet")) != stamp["daily"][name]:
            raise ValueError("Unexpected delisting or benchmark input")
    m, store, _ = load(market, folder, minutes=minutes)
    plans = load_plan(DEFAULT, ends(m.dates), m.symbols)
    index = index_returns(daily/"index_daily.parquet", m.dates)
    paths, trades, audit = replay(m, store, plans, daily/"stock_basic.parquet")
    tables = evaluate(paths, trades, marks(m, store), index)
    if len(paths) != 18 or len(tables["pairs"]) != 10:
        raise ArithmeticError("Unexpected comparison family")
    tables["audit"] = audit
    report.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(report/("v5_cash_"+name+".csv"), index=False, float_format="%.9f")
    if daily_paths is not None:
        pd.concat([v[["ret", "exposure"]].rename_axis("date").reset_index().assign(model=k, scenario=s)
                   for (k, s), v in paths.items()], ignore_index=True).to_parquet(daily_paths, index=False)
    stats = tables["results"]
    print(stats[stats.model.str.startswith("quarterly")][[
        "model", "scenario", "annual", "sharpe", "drawdown", "turnover", "exposure", "fees"
    ]].round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--minutes", type=Path, default=MINUTES)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--daily-paths", type=Path, help="Optional local diagnostic cache, keep private")
    run(**vars(p.parse_args()))
