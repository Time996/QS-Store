"""Same-clock, same-fee portfolio decisions and paired growth effects for the annual models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..brokerage import STANDARD
from ..intraday.sources import digest
from . import DAILY, REPORT, ROOT
from .capacity import Experiment, annual_results, execute, standard, tabulate
from .decision_review import CONTROLS, METHODS, PAIRS, scores_for
from .index_review import paired
from .risk_portfolio import RiskPolicy
from .signals import clocks
from .source import Market
from .windows import CAPACITY, Windows

BROAD = ("network", "hierarchy", "h_balance", "h_excess")
EXTRA = (("hierarchy_300", "network_300"), ("h_balance_300", "network_300"),
         ("h_excess_300", "network_300"), *((k+"_300", k) for k in BROAD))


def cases():
    for name in (*CONTROLS, *METHODS):
        p = RiskPolicy(name, name)
        yield Experiment("window", p, tariff=STANDARD)
        if name in BROAD:
            yield Experiment("window", RiskPolicy(name+"_300", name, count=300, retain=600),
                             tariff=STANDARD)
        if name in ("network", "hierarchy", "h_balance"):
            yield Experiment("double", p, fees=2., tariff=STANDARD)
            yield Experiment("one_percent", p, participation=.01, tariff=STANDARD)
            for size in (1_000_000, 50_000_000):
                yield Experiment("window", p, capital=size, tariff=STANDARD)


def growth_tests(base, comparisons):
    f = base.pivot(index="date", columns="model", values="ret")
    pairs = [(k, j, f[k], f[j]) for k, j in comparisons]
    out = paired(pairs)
    for name, subset in (("recent", f.index.year >= 2025), ("without_2024", f.index.year != 2024)):
        returns = np.expm1(np.log1p(f[subset]).mean()*252)
        out[name+"_difference"] = [returns[k]-returns[j] for k, j in comparisons]
    return out


def estimates(curves):
    """CAGR sections complement the legacy 'recent' and 'without_2024' Sharpe columns."""
    stats = tabulate(curves)
    keys = ["scenario", "model", "capital"]
    for label, subset in (("recent", curves.date.dt.year >= 2025),
                          ("without_2024", curves.date.dt.year != 2024)):
        growth = np.expm1(curves[subset].groupby(keys).ret.agg(lambda r: np.log1p(r).mean())*252)
        stats = stats.merge(growth.rename(label+"_annual").reset_index(), on=keys, validate="1:1")
    return stats


def write(root, report, prefix, curves, audit, comparisons):
    report.mkdir(exist_ok=True, parents=True)
    curves.to_parquet(root/f"{prefix}_paths.parquet", index=False, compression="zstd")
    base = standard(curves)
    result = estimates(curves)
    pairs = growth_tests(base, comparisons)
    for key, table in (("results", result), ("audit", pd.DataFrame(audit)), ("annual", annual_results(base)),
                       ("growth", pairs)):
        table.to_csv(report/f"{prefix}_{key}.csv", index=False, float_format="%.9f")
    print(standard(result)[["model", "annual", "sharpe", "drawdown", "recent_annual",
                            "without_2024_annual", "buy_ratio"]].round(4).to_string(index=False), flush=True)
    print("reconciled", sum(x["children"] for x in audit), flush=True)


def resolve(root, daily, m):
    basic = daily/"stock_basic.parquet"
    if digest(basic) != json.loads((root/"calendar.json").read_text())["daily"]["stock_basic"]:
        raise ValueError("Different corporate action calendar")
    plan = clocks(m.dates)
    return basic, plan.loc[plan.month, "t"]


def run(root, daily, capacity, report):
    m = Market(root)
    basic, schedule = resolve(root, daily, m)
    scores = scores_for(root, m, METHODS, ("lgb158", "mix158"))
    allowed = ["t", "sid", *CONTROLS, *METHODS]
    ranked = scores.loc[scores.t.isin(schedule), allowed].copy()
    del scores
    audit = []
    curves, _, _ = execute(m, ranked, basic, Windows(m, capacity), cases(), audit=audit)
    write(root, report, "decision", curves, audit, (*PAIRS, *EXTRA))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--capacity", type=Path, default=CAPACITY)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    run(a.root, a.daily, a.capacity, a.report)
