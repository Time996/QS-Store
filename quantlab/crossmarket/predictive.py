"""Common-calendar model diagnostics and incremental effects, separate from trading returns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..research_review import stationary
from . import FIRST, REPORT, ROOT
from .forecast import PREDICTORS, read_predictions
from .ranks import cross_diagnostics, load_ranks, sections
from .source import Market

PAIRS = (("ridge", "daily"), ("tree", "ridge"), ("network", "ungated"),
         ("network", "ridge"), ("fusion", "daily"), ("fusion", "ridge"),
         ("fusion", "turnover_control"), ("value", "ridge"))


def panel(root, m):
    data = load_ranks(root)
    scores = read_predictions(root, data, m)
    fields = ["t", "sid", "adv", "size", "calm", "low_rv", "money", "shock", "uptrend",
              "blocked", "limited5", "limited20", "r5", "r20", "y5", "y20"]
    formed = data.loc[data.t >= m.dates.searchsorted(FIRST), fields].reset_index(drop=True)
    formed[list(PREDICTORS)] = scores[list(PREDICTORS)]
    return formed


def evaluate(m, scores, horizon, methods=PREDICTORS):
    weekly = ~m.dates.to_period("W-FRI").duplicated()
    t = scores.t.to_numpy()
    use = weekly[t] & (t + horizon < len(m.dates))
    dataset = scores.loc[use]
    rows = []
    for s in sections(t[use]):
        f = dataset.iloc[s]
        x = f[list(methods)].to_numpy(dtype=float)
        y = f[f"y{horizon}"].to_numpy(dtype=float)
        ret = f[f"r{horizon}"].to_numpy(dtype=float)
        snap = cross_diagnostics(x, y, ret, f["size"].to_numpy())
        cutoff = m.dates[f.t.iloc[0]]
        rows.append(pd.DataFrame(dict(model=methods, date=cutoff, horizon=horizon,
                                      n=len(f), **snap)))
    return pd.concat(rows, ignore_index=True)


def aggregate(daily, contrasts=PAIRS):
    stats, pairs = [], []
    for h, part in daily.groupby("horizon"):
        avg = part.groupby("model").mean(numeric_only=True)
        ix = stationary(part.date.nunique(), 13, 4999)
        avg["weeks"] = part.date.nunique()
        upper = part.pivot(index="date", columns="model", values="high")
        avg["days_positive"] = (upper > 0).mean()
        avg["recent"] = upper[upper.index.year >= 2025].mean()
        avg["years_positive"] = (upper.groupby(upper.index.year).mean() > 0).sum()
        avg["without_2024"] = upper[upper.index.year != 2024].mean()
        stats.append(avg.reset_index())
        for metric in ("ic", "high", "size_adj"):
            matrix = part.pivot(index="date", columns="model", values=metric)
            values = np.column_stack([matrix[a]-matrix[b] for a,b in contrasts])
            if not np.isfinite(values).all():
                raise ValueError("Missing model diagnostic")
            mean = values.mean(axis=0)
            boot = np.column_stack([col[ix].mean(axis=1) for col in values.T])
            extreme = abs(boot - mean).max(axis=1)
            width = np.quantile(extreme, .95)
            for j, (model, control) in enumerate(contrasts):
                lo, hi = np.quantile(boot[:, j], [.025, .975])
                pairs.append(dict(horizon=h, metric=metric, model=model, control=control, delta=mean[j],
                                  lo=lo, hi=hi, sim_lo=mean[j]-width, sim_hi=mean[j]+width,
                                  p=(1+(extreme >= abs(mean[j])).sum())/(1+len(extreme))))
    return pd.concat(stats, ignore_index=True), pd.DataFrame(pairs)


def run(root, report):
    m = Market(root)
    scores = panel(root, m)
    daily = pd.concat([evaluate(m, scores, h) for h in (5, 20)], ignore_index=True)
    summary, pairs = aggregate(daily)
    annual = daily.groupby(["model", "horizon", daily.date.dt.year]).agg(
        weeks=("ic", "count"), rank_ic=("ic", "mean"), high=("high", "mean"),
        low=("low", "mean"), size_adj=("size_adj", "mean"))
    report.mkdir(parents=True, exist_ok=True)
    summary.to_csv(report / "model_signals.csv", index=False, float_format="%.9f")
    pairs.to_csv(report / "model_pairs.csv", index=False, float_format="%.9f")
    annual.to_csv(report / "model_years.csv", float_format="%.9f")
    scores.to_parquet(root / "scored.parquet", compression="zstd", index=False)
    daily.to_parquet(root / "model_details.parquet", index=False)
    print(summary.query("horizon==20")[["model", "ic", "high", "low", "size_adj", "recent",
                                         "without_2024"]].round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.root, args.report)
