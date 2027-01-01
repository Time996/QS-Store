"""Reprice published v5 allocations without ranking, refitting or accessing held-out returns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..intraday.focus_windows import DEFAULT, universe
from ..intraday.sources import digest
from ..timing.evaluate import drawdown
from . import REPORT, ROOT
from .source import Market

PLAN = "3b3b7dc65d6a452faf41007682c2559ded581b86cb367eb78af334e801fec784"
# The calendar revision changed reporting columns. The underlying targets are identical.
REVISED = "d3a47e31dbbf98aae8d14303123cb6b1ca2d56245f7a15d706e2c13f7c5c5bd7"
PERIODS = "9cdb451e07a56cab1a3a0f1e6d5be38c5e9df599d9fae081794f453c767e4634"
FIRST = "2022-12-30"
LAST = "2026-11-30"
HOLD = {"monthly": 1, "quarterly": 3, "semi_annual": 6, "annual": 12, "two_year": 24}
PROFILES = {"high": .10, "balanced": .05}


def ends(dates):
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Need an ordered trading calendar")
    dates = dates[(dates >= FIRST) & (dates <= LAST)]
    me = dates[~dates.to_period("M").duplicated(keep="last")]
    if not me.to_period("M").equals(pd.period_range(FIRST, LAST, freq="M")) or (
            str(me[0].date()) != FIRST or str(me[-1].date()) != LAST):
        raise ValueError("Incomplete month-end series")
    return me


def clock_diagnostics(dates, me):
    ix = dates.get_indexer(me)
    if (ix < 0).any() or (np.diff(ix) <= 0).any():
        raise ValueError("Inconsistent month ends")
    n = np.diff(ix)
    return pd.DataFrame(dict(start=me[:-1], end=me[1:], sessions=n,
                             duplicate=np.maximum(20-n, 0), omitted=np.maximum(n-20, 0),
                             incomplete_on_quarter_update=(me[1:].month % 3 == 0) & (n < 20),
                             incomplete_on_annual_update=(me[1:].month == 12) & (n < 20)))


def weights(text, limit, names, count=30):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate allocation")
        return dict(pairs)
    raw = json.loads(text, object_pairs_hook=unique)
    if not isinstance(raw, dict) or len(raw) != count or any(
            not re.fullmatch(r"(sh|sz)\.\d{6}", k) for k in raw):
        raise ValueError("Unexpected roster")
    w = pd.Series(raw, dtype=float)
    w.index = w.index.str.upper().str.replace(".", "", regex=False)
    if (not w.index.isin(names).all() or not np.isfinite(w).all() or (w <= 0).any()
            or w.max() > limit+1.e-9 or abs(w.sum()-1.) > 1.e-9):
        raise ValueError("Invalid original allocation")
    return w.sort_index()


def load_plan(path, me, symbols):
    if digest(path) not in (PLAN, REVISED):
        raise ValueError("Expected the archived PR 78 allocations")
    f = pd.read_csv(path, usecols=["signal_date", "cycle", "profile", "weights", "selection_date",
                                  "selection_fdr_fallback"], parse_dates=["signal_date", "selection_date"])
    if f.duplicated(["signal_date", "cycle", "profile"]).any() or (
            f.selection_date > f.signal_date).any() or set(f.cycle) != set(HOLD) or set(f.profile) != set(PROFILES):
        raise ValueError("Duplicated or unexpected plan")
    plans = {}
    for cycle, hold in HOLD.items():
        for profile, cap in PROFILES.items():
            g = f.loc[(f.cycle == cycle) & (f.profile == profile)].sort_values("signal_date")
            if not pd.DatetimeIndex(g.signal_date).equals(me[::hold]):
                raise ValueError("Missing or late signal")
            plans[cycle+"_"+profile] = {
                row.signal_date: weights(row.weights, cap, symbols)
                for row in g.itertuples() if row.signal_date < me[-1]}
    return plans


def old_cost(old, new):
    delta = new.subtract(old, fill_value=0.)
    return float(delta.clip(lower=0).sum()*.00075 - delta.clip(upper=0).sum()*.00125)


def reprice(mark, me, plan, *, fixed):
    """Only change the clock. Keep the legacy target-to-target cost in both arms."""
    at = mark.index.get_indexer(me)
    if (at < 0).any() or (np.diff(at) <= 0).any() or me[0] not in plan:
        raise ValueError("Calendar or first target missing")
    w = old = pd.Series(dtype=float)
    period = []
    for i, dt in enumerate(me[:-1]):
        fee = 0.
        if dt in plan:
            w = plan[dt].copy()
            fee = old_cost(old, w)
            old = w.copy()
        end = at[i]+20 if fixed else at[i+1]
        if end >= len(mark) or mark.index[end] > me[-1]:
            raise ValueError("Cannot price an incomplete label")
        selected = mark.loc[:, w.index]
        x = selected.iloc[end] / selected.iloc[at[i]]
        if not np.isfinite(x).all() or (x <= 0).any():
            raise ValueError("Unpriced holding")
        gross = float(w @ x)
        w = w*x/gross
        period.append(gross*(1-fee)-1)
    return np.asarray(period)


def summary(returns):
    r = np.asarray(returns, dtype=float)
    if not len(r) or not np.isfinite(r).all() or (r <= -1.).any():
        raise ValueError("Bad period returns")
    return dict(months=len(r), total=np.prod(1.+r)-1., annual=np.expm1(12*np.log1p(r).mean()),
                monthly_drawdown=drawdown(r))


def calculate(m, path=DEFAULT):
    me = ends(m.dates)
    names = pd.Index(universe(path))
    ids = m.symbols.get_indexer(names)
    if (ids < 0).any():
        raise ValueError("Unmatched stock")
    plans = load_plan(path, me, names)
    halt = m.dates.searchsorted(me[-1], side="right")
    raw = m.close[:halt, ids].astype(float) * m.factor[:halt, ids].astype(float)
    raw = pd.DataFrame(raw, index=m.dates[:halt], columns=names)
    mark = raw.where(raw > 0)
    rows, shifts = [], []
    for key, plan in plans.items():
        old = reprice(mark, me, plan, fixed=True)
        aligned = reprice(mark, me, plan, fixed=False)
        periods = [len(old)]
        if key.startswith("quarterly"):
            periods.append(len(old)//3*3)
            shifts.extend(dict(model=key, start=me[i], month_end=me[i+1],
                               label_end=m.dates[m.dates.get_loc(me[i])+20],
                               fixed20=a, calendar=b, log_difference=np.log1p(a)-np.log1p(b))
                          for i, (a, b) in enumerate(zip(old, aligned, strict=True)))
        for n in periods:
            pair = dict(model=key, first=me[0], last=me[n])
            for mode, series in (("fixed20", old), ("calendar", aligned)):
                rows.append(dict(**pair, clock=mode, **summary(series[:n])))
    return clock_diagnostics(m.dates, me), pd.DataFrame(rows), pd.DataFrame(shifts)


def compare_archive(pricing, path):
    """Separate the independent price source discrepancy from the clock change."""
    if digest(path) != PERIODS:
        raise ValueError("Expected the archived PR 78 period aggregates")
    frame = pd.read_csv(path, usecols=["profile", "cycle", "signal_date", "end_date", "net"])
    table = pricing.loc[pricing.months == 45].pivot(index="model", columns="clock", values="total")
    out = []
    for profile in PROFILES:
        model = "quarterly_"+profile
        observed = frame.loc[(frame.cycle == "quarterly") & (frame.profile == profile)
                             & (frame.end_date <= "2026-09-30")].sort_values("signal_date")
        if (len(observed) != 15 or observed.signal_date.iloc[0] != FIRST
                or observed.end_date.iloc[-1] != "2026-09-30"
                or not np.array_equal(observed.end_date.values[:-1], observed.signal_date.values[1:])
                or not np.isfinite(observed.net).all()):
            raise ValueError("Missing completed calendar quarter")
        published = float((1.+observed.net).prod()-1)
        fixed, calendar = table.loc[model, ["fixed20", "calendar"]]
        out.append(dict(model=model, quarters=len(observed), published_total=published,
                        fixed_total=fixed, calendar_total=calendar, source_gap=fixed-published,
                        clock_effect=calendar-fixed))
    return pd.DataFrame(out)


def run(root, report, periods=None):
    m = Market(root)
    m.verify()
    days, table, shifts = calculate(m)
    comparison = compare_archive(table, periods) if periods is not None else None
    report.mkdir(parents=True, exist_ok=True)
    days.to_csv(report/"v5_clocks.csv", index=False)
    table.to_csv(report/"v5_pricing.csv", index=False, float_format="%.9f")
    shifts.to_csv(report/"v5_monthly_clocks.csv", index=False, float_format="%.9f")
    if comparison is not None:
        comparison.to_csv(report/"v5_reconciliation.csv", index=False, float_format="%.9f")
    print(days[["sessions", "duplicate", "omitted"]].sum())
    print(table[table.model.str.startswith("quarterly")].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--periods", type=Path, help="Optional pre-calendar v5 period file from a92156c")
    run(**vars(parser.parse_args()))
