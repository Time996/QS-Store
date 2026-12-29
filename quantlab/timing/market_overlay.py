"""Test whether a weekly cross-sectional warning improves 002130's own inventory decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..crossmarket import PRIMARY as SYMBOL, ROOT as CROSS
from ..crossmarket.forecast import read_predictions
from ..crossmarket.ranks import load_ranks
from ..crossmarket.signals import clocks
from ..crossmarket.source import Market
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import policies, reference, replay
from .dual_clock import AM
from .dual_train import prepare
from .reversal_check import rules
from .train import YEARS


def carry(observations, schedule, dates, lag=0):
    """A missing new rating resets the previous one. Its maximum age is five sessions."""
    if (lag not in (0, 1) or not dates.is_monotonic_increasing or not dates.is_unique
            or not schedule.isin(dates).all() or not observations.index.isin(schedule).all()
            or not observations.index.is_unique or not schedule.is_monotonic_increasing or not schedule.is_unique):
        raise ValueError("Invalid publication calendar")
    stamps = dates.get_indexer(schedule)
    frame = observations.reindex(schedule)
    i = np.arange(len(dates))
    last = np.searchsorted(stamps, i - lag, side="right") - 1
    if not len(stamps):
        raise ValueError("No publication dates")
    use = (last >= 0) & (i - stamps[last.clip(min=0)] <= 5)
    out = pd.DataFrame(np.nan, index=dates, columns=frame.columns)
    out.loc[use] = frame.to_numpy(dtype=float)[last[use]]
    return out


def observations(cross, dates):
    m = Market(cross)
    if not np.array_equal(dates.to_numpy(), m.dates.to_numpy()):
        raise ValueError("Market and single-stock clocks differ")
    data = load_ranks(cross)
    forecasts = read_predictions(cross, data, m)
    active = clocks(dates)
    eligible = pd.DatetimeIndex(active.loc[(active.week | active.month) & (active.date >= FIRST), "date"])
    fields = ["fusion","network","turnover_control"]
    own = forecasts.loc[forecasts.sid == m.symbols.get_loc(SYMBOL)].set_index("t")[fields]
    own.index = dates[own.index]
    own = own[own.index.isin(eligible)]
    return carry(own, eligible, dates), carry(own, eligible, dates, lag=1)


def strategies(d, morning, state, late):
    raw, trim = morning.robust, morning.robust_trim
    fail = rules(d, trim).failure
    state = state.reindex(raw.index)
    down = state.fusion <= -.6
    up = state.fusion >= .6
    def reduce(w, cut):
        return w * np.where(cut, .2, 1.)
    plus = (fail + .20 * up.astype(float)).clip(upper=1.)
    return pd.DataFrame(dict(robust=raw, trim=trim, failure=fail, main=reduce(fail, down),
                             lagged=reduce(fail, late.fusion.reindex(raw.index) <= -.6),
                             network=reduce(fail, state.network <= -.6),
                             turnover=reduce(fail, state.turnover_control <= -.6),
                             increase=plus, symmetric=reduce(plus, down),
                             early_cut=reduce(raw, down), trim_cut=reduce(trim, down),
                             scaled=fail*.60, main_scaled=reduce(fail, down)*.60))


def separate(event, horizon):
    """Accept the first event, then ignore both directions until the label has matured."""
    if horizon < 1:
        raise ValueError("Invalid holding horizon")
    accepted = np.zeros(len(event), dtype=bool)
    first = 0
    for j in np.flatnonzero(event):
        if j >= first:
            accepted[j] = True
            first = j + horizon
    return accepted


def action_summary(paths, marks):
    out = []
    for model, f in paths.groupby("model", sort=True):
        if not f.index.equals(marks.index):
            raise ValueError("Action sample calendar mismatch")
        side = np.sign(f.am_fill.to_numpy())
        material = f.turnover.to_numpy() >= .1
        for h in (5, 20):
            future = (marks.shift(-h) / marks - 1).to_numpy()
            for independent in (False, True):
                events = separate(material, h) if independent else material
                for name, code in (("increase", 1), ("decrease", -1)):
                    choose = events & (side == code)
                    y = future[choose & np.isfinite(future)]
                    out.append(dict(model=model, horizon=h, disjoint=independent, action=name,
                                    selected=int(choose.sum()), n=len(y), correct=int((code*y>0).sum()),
                                    accuracy=(code*y>0).mean() if len(y) else np.nan,
                                    mean=y.mean() if len(y) else np.nan, median=np.median(y) if len(y) else np.nan))
    return pd.DataFrame(out)


def run(root, minutes, report, cross):
    meta, d, _, raw, grid = prepare(root, minutes, PRIMARY)
    del raw
    dates = d.index[d.index.year >= min(YEARS)]
    votes = pd.DataFrame({"robust": reference(root, meta, dates)})
    morning = policies(votes, d)
    state, late = observations(cross, d.index)
    targets = strategies(d, morning, state, late)
    pairs = [(k,"failure") for k in ("main","lagged","network","turnover","increase","symmetric")]
    pairs += [("early_cut","robust"), ("trim_cut","trim"), ("main_scaled","scaled"), ("main","lagged")]
    replay(d, grid, targets, pairs, root, report, "overlay")
    paths = pd.read_parquet(root/"overlay_paths.parquet")
    price = pd.Series(grid.price[:, AM+15], index=d.index)
    mark = (price.where(grid.quantity[:, AM+15] > 0) * d.factor).loc[FIRST:]
    stats = action_summary(paths, mark)
    stats.to_csv(report / "overlay_actions.csv", index=False, float_format="%.8f")
    active = state.loc[FIRST:]
    coverage = pd.DataFrame({"valid": active.notna().sum(), "lower": active.le(-.6).sum(),
                             "upper": active.ge(.6).sum(), "total": len(active)})
    coverage.to_csv(report / "overlay_availability.csv", index_label="score")
    print(coverage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cross", type=Path, default=CROSS)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--minutes", type=Path, default=MINUTES)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.root, args.minutes, args.report, args.cross)
