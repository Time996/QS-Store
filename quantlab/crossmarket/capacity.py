"""Capital, execution and participation experiments on frozen cross-sectional rankings."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..brokerage import Tariff, effective
from ..timing.execution import Assumptions
from . import DAILY, REPORT, ROOT
from .attribution import liquidity
from .book import Book, sessions
from .portfolio import pairing, statistics
from .risk_portfolio import RiskPolicy, inputs, select, summarize, versus_indices
from .route import Route, TEN
from .signals import clocks
from .windows import CAPACITY, Windows

BASE = (
    RiskPolicy("fusion"), RiskPolicy("network","network"), RiskPolicy("turnover_control","turnover_control"),
    RiskPolicy("stable","stable"), RiskPolicy("equal","equal"), RiskPolicy("ridge","ridge"),
    RiskPolicy("daily","daily"), RiskPolicy("tree","tree"), RiskPolicy("ungated","ungated"),
    RiskPolicy("risk",risk=True), RiskPolicy("liquid",liquid=True), RiskPolicy("larger",exclude_small=True),
    RiskPolicy("fusion_500",retain=500), RiskPolicy("fusion_300",count=300,retain=600),
    RiskPolicy("fusion_slow",replacements=20), RiskPolicy("network_slow","network",replacements=20),
    RiskPolicy("fusion_amount",bucket="amount"), RiskPolicy("fusion_both",bucket="both"),
    RiskPolicy("network_300","network",count=300,retain=600),
)
MAIN = ("fusion","network","turnover_control","stable","fusion_slow","fusion_300","liquid")
SIZES = (1_000_000, 10_000_000, 50_000_000, 100_000_000)
PAIRS = (("fusion","equal"),("fusion","stable"),("fusion","turnover_control"),("fusion","ridge"),
         ("network","ungated"),("network","fusion"),("fusion_500","fusion"),("fusion_slow","fusion"),
         ("fusion_300","fusion"),("network_300","network"),("liquid","fusion"),("larger","fusion"),
         ("fusion_amount","fusion"),("fusion_both","fusion"),("risk","fusion"))


@dataclass(frozen=True)
class Experiment:
    scenario: str
    policy: RiskPolicy
    capital: int = 10_000_000
    participation: float = .05
    fees: float = 1.
    minutes: tuple = TEN
    record: bool = False
    tariff: Tariff | None = None

    @property
    def key(self):
        return self.scenario, self.policy.key, self.capital


def experiments():
    for p in BASE:
        yield Experiment("window", p, record=True)
        if p.key in MAIN:
            for size in SIZES:
                if size != 10_000_000:
                    yield Experiment("window", p, size)
            yield Experiment("minute", p, minutes=(610,))
            yield Experiment("delayed", p, minutes=(630,))
            yield Experiment("one_percent", p, participation=.01)
            yield Experiment("double", p, fees=2.)


def execute(m, scores, basic, store, specs, selector=select, *, audit=None):
    """All variants see the same calendar. Holdings and cash never transfer across experiments."""
    specs = tuple(specs)
    books = {s.key: Book(len(m.symbols), Assumptions(capital=float(s.capital), band=0.,
                      minute_fraction=s.participation),s.fees) for s in specs}
    if not specs or len(books) != len(specs):
        raise ValueError("Empty or duplicated experiment")
    base = {k: b.cfg for k, b in books.items()}
    if audit is not None:
        from .enhancement import Check
        if any(s.record or s.tariff is None for s in specs) or len(audit):
            raise ValueError("Streaming audit needs an empty list, a tariff and no retained child log")
        checks = {s.key: Check(books[s.key], s.tariff) for s in specs}
        small = dict.fromkeys(books, 0.)
        purchased = dict.fromkeys(books, 0.)
    if any(s.policy.weekly for s in specs):
        raise ValueError("This study is monthly")
    schedule = clocks(m.dates)
    times = set(schedule.loc[schedule.month,"t"])
    rosters = {k:f for k, f in scores[scores.t.isin(times)].groupby("t", sort=True)}
    for t, day in sessions(m, basic):
        windows = {}
        for s in specs:
            book = books[s.key]
            if s.tariff is not None:
                book.cfg = effective(base[s.key], day.date, s.tariff)
            if s.minutes not in windows:
                windows[s.minutes] = Route.for_session(m, store, t, day, s.minutes)
            target = None
            if t in times:
                target = selector(rosters[t], s.policy, book.shares, m.symbols)
            book.step(day, target, record=s.record or audit is not None, router=windows[s.minutes])
            if audit is not None:
                for _, j, _, _, value, _ in book.trades:
                    if value > 0:
                        purchased[s.key] += value
                        if day.adv[j] < 1.e8:
                            small[s.key] += value
                checks[s.key].update(book, day, windows[s.minutes])
        if day.date.month == 12 and t in times:
            print("finished months to", day.date.date(), "books", len(books), flush=True)
    curves, trades, children = [], [], []
    cols = ["date","sid","order","filled","value","fee"]
    for s in specs:
        book = books[s.key]
        identify = dict(scenario=s.scenario, model=s.policy.key, capital=s.capital)
        curves.append(book.result().reset_index().assign(**identify))
        if audit is not None:
            check = checks[s.key]
            fees = check.costs.totals()
            if (abs(fees["fees"] - curves[-1].fee.sum()) > .001 or
                    check.fills != curves[-1].children.sum() or check.costs.tickets != check.fills):
                raise ArithmeticError("Inconsistent monthly ticket totals")
            bought = purchased[s.key]
            audit.append(dict(**identify, children=check.fills, parents_executed=check.parents,
                              peak=check.peak, minimum_cash=check.minimum, balance_error=check.error,
                              below_100m=small[s.key]/bought if bought else np.nan, **fees))
        if s.record:
            trades.append(pd.DataFrame(book.trades, columns=cols).assign(**identify))
            children.append(pd.DataFrame(book.children, columns=cols[:2]+["minute"]+cols[2:]).assign(**identify))
        del books[s.key]
    together = lambda tables: pd.concat(tables, ignore_index=True) if tables else None
    return together(curves), together(trades), together(children)


def rates(g):
    n = g.requests.sum()
    return dict(parents=n, fills=g.children.sum(), complete=(g.buys.sum()+g.sells.sum()-g.partial.sum())/max(n,1),
                buy_ratio=g.buy_done.sum()/g.buy_goal.sum() if g.buy_goal.sum() else np.nan,
                sell_ratio=g.sell_done.sum()/g.sell_goal.sum() if g.sell_goal.sum() else np.nan,
                peak_participation=g.peak_participation.max())


def tabulate(curves):
    rows = []
    for (scenario,capital), f in curves.groupby(["scenario","capital"],sort=False):
        base = summarize(f).assign(scenario=scenario,capital=capital)
        fractions = pd.DataFrame([dict(model=k,**rates(g)) for k,g in f.groupby("model")])
        rows.append(base.merge(fractions, on="model",validate="one_to_one"))
    return pd.concat(rows, ignore_index=True)


def annual_results(base):
    result = []
    for (model, year), g in base.groupby(["model",base.date.dt.year]):
        result.append(dict(model=model,year=year,**statistics(g),**rates(g)))
    return pd.DataFrame(result)


def standard(curves):
    return curves[(curves.scenario == "window") & (curves.capital == 10_000_000)]


def save(root, prefix, curves, trades, children):
    for key, table in (("paths",curves), ("orders",trades), ("fills",children)):
        if table is not None:
            table.to_parquet(root / f"{prefix}_{key}.parquet", compression="zstd", index=False)


def run(root, daily, capacity, report):
    m, scores, benchmarks = inputs(root, daily)
    store = Windows(m, capacity)
    curves, trades, children = execute(m, scores, daily/"stock_basic.parquet", store, experiments())
    save(root, "capacity", curves, trades, children)
    base = standard(curves)
    summary = tabulate(curves)
    report.mkdir(exist_ok=True, parents=True)
    for key, table in (("results",summary), ("annual",annual_results(base)),
                       ("liquidity",liquidity(m,trades,scores)), ("pairs",pairing(base, PAIRS)),
                       ("indices",versus_indices(base, benchmarks))):
        table.to_csv(report / ("capacity_"+key+".csv"), index=False, float_format="%.9f")
    print(standard(summary)[["model","annual","sharpe","drawdown","exposure","buy_ratio","sell_ratio",
                         "turnover","recent","without_2024"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--capacity", type=Path, default=CAPACITY)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.root, args.daily, args.capacity, args.report)
