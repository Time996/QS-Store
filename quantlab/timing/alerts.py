"""Score distinct changes of state, including orders with no fill. No trade recommendations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..research_review import stationary
from . import FIRST, PRIMARY, REPORT, ROOT
from .evaluate import read_data
from .features import outcomes
from .risk_budget import threshold_signal


def switches(weight):
    """The first observation establishes the state. Do not count the initial allocation as a hit."""
    if not weight.index.is_unique or not weight.index.is_monotonic_increasing:
        raise ValueError("Expected unique chronological observations")
    target = threshold_signal(weight)
    return np.sign(target - target.ffill().shift()).fillna(0).astype(int)


def disjoint(actions, horizon):
    """Block later signals of either sign without inspecting their future returns."""
    if horizon < 1:
        raise ValueError("Expected a positive holding horizon")
    keep = np.zeros(len(actions), dtype=bool)
    start = 0
    for i in np.flatnonzero(actions.to_numpy()):
        if i >= start:
            keep[i] = True
            start = i + horizon
    return pd.Series(keep, index=actions.index)


def score_event(returns, alert, filled, direction, ix):
    """Block bootstrap a lift vs the same clock, including zero returns as misses on both sides."""
    if not returns.index.equals(alert.index) or not alert.index.equals(filled.index) or direction not in (-1, 1):
        raise ValueError("Invalid event comparison")
    valid = returns.notna()
    event = alert & valid
    hit = (direction * returns > 0)
    def rates(mask):
        n = mask.to_numpy()[ix].sum(axis=1)
        hits = (mask & hit).to_numpy()[ix].sum(axis=1)
        return hits / np.where(n > 0, n, np.nan)
    diff = rates(event) - rates(valid)
    finite = diff[np.isfinite(diff)]
    lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
    r = direction * returns[event]
    return dict(signals=int(alert.sum()), filled=int((alert & filled).sum()), events=len(r),
                hits=int(hit[event].sum()), rate=hit[event].mean(), unconditional=hit[valid].mean(),
                lift=hit[event].mean()-hit[valid].mean(), lo=lo, hi=hi,
                mean_signed=r.mean(), median_signed=r.median(), p10=r.quantile(.10), p90=r.quantile(.90))


def evaluate(weight, forward, fill, repetitions=1999):
    moves = switches(weight).reindex(forward.index)
    if moves.isna().any() or not forward.index.equals(fill.index):
        raise ValueError("Inconsistent signal calendar")
    records = []
    ix = stationary(len(forward), 20, repetitions)
    for horizon, r in forward.items():
        for sample, keep in [("all", moves.ne(0)), ("disjoint", disjoint(moves, horizon))]:
            for label, side in [("reduce", -1), ("restore", 1)]:
                stats = score_event(r, keep & moves.eq(side), fill * side > 0, side, ix)
                records.append(dict(sample=sample, horizon=horizon, signal=label, **stats))
    return pd.DataFrame(records)


def run(root, report):
    _, panel, _ = read_data(root)
    weight = pd.read_parquet(root/"neural"/PRIMARY/"policy.parquet").target_robust
    paths = pd.read_parquet(root/"trim_paths.parquet")
    fill = paths.loc[paths.fraction.eq(1.), "am_fill"]
    forward = outcomes(panel.loc[PRIMARY], (1, 5, 10, 20)).loc[FIRST:]
    results = evaluate(weight, forward, fill)
    report.mkdir(exist_ok=True, parents=True)
    results.to_csv(report/"trim_alerts.csv", index=False, float_format="%.8f")
    print(results.query("sample == 'all'")[["signal","horizon","filled","events","hits","rate","unconditional","lo","hi"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.root, args.report)
