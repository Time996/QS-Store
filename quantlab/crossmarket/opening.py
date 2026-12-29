"""Same-session market diagnostics, including Beijing without unobserved corporate actions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import FIRST, REPORT, ROOT
from .source import Market


def sort_day(morning):
    """Rank before reading any post-decision price. Ties stay together."""
    ranks = morning.rank(axis=1, method="average", pct=True)
    valid = morning.count(axis=1).ge(30)
    return np.ceil(ranks * 5).where(valid, axis=0)


def diagnostic(market, venue):
    columns = market.symbols.str.startswith(venue)
    dates = market.dates[market.dates >= FIRST]
    index = np.ix_(market.dates >= FIRST, columns)

    def px(key):
        return pd.DataFrame(getattr(market, key)[index].astype(float), index=dates,
                            columns=market.symbols[columns])

    morning = px("p1000") / px("p935") - 1
    groups = sort_day(morning)
    later = 10000 * (px("p1430") / px("p1010") - 1)
    eligible = groups.notna()
    rows = []
    for k in range(1, 6):
        offered = groups.eq(k)
        x = later.where(offered)
        records = pd.DataFrame(dict(venue=venue, bucket=k, observed=offered.sum(axis=1),
                                    marked=x.count(axis=1), formation_bp=morning.where(offered).mean(axis=1)*10000,
                                    subsequent_bp=x.mean(axis=1), positive=x.gt(0).where(x.notna()).mean(axis=1),
                                    adjusted_bp=x.mean(axis=1)-later.where(eligible).mean(axis=1)))
        rows.append(records.loc[eligible.any(axis=1)])
    return pd.concat(rows).rename_axis("date").reset_index()


def summarize(rows):
    rows = rows.copy()
    rows["period"] = rows.date.dt.year.astype(str)
    rows = pd.concat([rows, rows.assign(period="all")], ignore_index=True)
    table = rows.groupby(["venue", "period", "bucket"])
    out = table.agg(days=("subsequent_bp", "count"), observed=("observed", "sum"), marked=("marked", "sum"),
                    formation_bp=("formation_bp", "mean"), subsequent_bp=("subsequent_bp", "mean"),
                    adjusted_bp=("adjusted_bp", "mean"), positive=("positive", "mean"))
    return out.reset_index()


def differences(rows):
    from ..research_review import stationary
    result = []
    for venue, group in rows.groupby("venue"):
        daily = group.pivot(index="date", columns="bucket", values="subsequent_bp")
        pair = (daily[5] - daily[1]).dropna()
        for label, x in [("all", pair), *pair.groupby(pair.index.year)]:
            draws = stationary(len(x), 20, 4999)
            lo, hi = np.quantile(x.to_numpy()[draws].mean(axis=1), [.025, .975])
            result.append(dict(venue=venue, period=label, paired=len(x), strongest_minus_weakest=x.mean(),
                               median=x.median(), positive=(x > 0).mean(), lo=lo, hi=hi))
    return pd.DataFrame(result)


def run(root, report):
    market = Market(root)
    sessions = pd.concat([diagnostic(market, venue) for venue in ("SH", "SZ", "BJ")], ignore_index=True)
    stats = summarize(sessions)
    sessions.to_parquet(root / "opening.parquet", index=False)
    report.mkdir(parents=True, exist_ok=True)
    stats.to_csv(report / "opening.csv", index=False, float_format="%.8f")
    differences(sessions).to_csv(report / "opening_paired.csv", index=False, float_format="%.8f")
    print(stats.query("period=='all' and bucket in [1,5]").round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.root, args.report)
