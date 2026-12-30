"""Monthly selection versus broad controls, with weekly, liquidity and execution stress tests."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday.sources import digest
from ..research_review import stationary
from ..signal_quality import sharpe
from ..timing.evaluate import drawdown
from ..timing.execution import Assumptions
from . import DAILY, FIRST, REPORT, ROOT
from .book import Book, sessions
from .forecast import PREDICTORS
from .predictive import panel
from .signals import clocks
from .source import Market


@dataclass(frozen=True)
class Policy:
    key: str
    signal: str = "fusion"
    count: int = 100
    retain: int = 200
    exclude_small: bool = False
    liquid: bool = False
    risk: bool = False
    weekly: bool = False


STRATEGIES = (
    Policy("equal", "equal"), Policy("stable", "stable"), Policy("equal_risk", "equal", risk=True),
    *(Policy(k, k) for k in PREDICTORS),
    Policy("direct", retain=100), Policy("weekly", weekly=True), Policy("larger", exclude_small=True),
    Policy("liquid", liquid=True), Policy("risk", risk=True),
)
SCENARIOS = (("regular", "p1010", 1., .01), ("delay", "p1030", 1., .01),
             ("double", "p1010", 2., .01), ("tight", "p1010", 1., .0005))


def selection(f, policy, held, symbols):
    """Use only pre-trade rankings. A lower rank cutoff avoids replacing every incumbent."""
    if f.sid.duplicated().any() or policy.count <= 0 or policy.retain < policy.count:
        raise ValueError("Invalid roster or policy")
    pool = f
    if policy.exclude_small:
        pool = pool[pool["size"] >= -.4]
    if policy.liquid:
        pool = pool[pool.adv >= 2.e8]
    if pool.empty:
        return {}
    ids = pool.sid.to_numpy(dtype=int)
    if policy.signal == "equal":
        ranked = ids[np.lexsort((ids, pool["size"].to_numpy()))]
        n = min(len(ranked), policy.count)
        picks = ranked[np.floor((np.arange(n) + .5) * len(ranked) / n).astype(int)]
    else:
        if policy.signal == "stable":
            # Deterministic priorities depend only on the current security code.
            key = np.asarray(symbols[ids].str[2:], dtype=np.int64)
            score = (key * 2654435761) % 4294967296
        else:
            score = pool[policy.signal].to_numpy()
        if not np.isfinite(score).all():
            raise ValueError("Missing pre-trade rank")
        rank = ids[np.lexsort((ids, -score))]
        incumbents = [j for j in rank[:policy.retain] if held[j] > 0]
        choices = set(incumbents[:policy.count])
        for j in rank:
            if len(choices) >= policy.count:
                break
            choices.add(j)
        picks = [j for j in rank[:policy.retain] if j in choices]
    wealth = .99
    if policy.risk:
        breadth = f.uptrend.mean()
        wealth *= .45 if breadth < .35 else (.75 if breadth < .5 else 1.)
    return {int(j): wealth / policy.count for j in picks}


def statistics(ledger):
    r = ledger.ret.to_numpy()
    annual = np.exp(np.log1p(r).mean() * 252) - 1
    return dict(days=len(ledger), net=np.prod(1 + r)-1, annual=annual, sharpe=float(sharpe(r)),
                drawdown=drawdown(r), exposure=ledger.exposure.mean(), held=ledger.holdings.mean(),
                biggest=ledger.biggest.max(), turnover=ledger.turnover.sum(),
                fees=ledger.fee.sum(), buys=int(ledger.buys.sum()), sells=int(ledger.sells.sum()),
                blocked_buy=int(ledger.blocked_buy.sum()), blocked_sell=int(ledger.blocked_sell.sum()),
                partial=int(ledger.partial.sum()), pending_days=int((ledger.pending > 0).sum()),
                writeoffs=int(ledger.writeoffs.sum()), lost=ledger.lost.sum())


def pairing(paths, pairs=None):
    returns = paths.pivot(index="date", columns="model", values="ret")
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Missing paired day")
    ix = stationary(len(returns), 20, repetitions=2999)
    main = ("fusion", "equal")
    pairs = pairs or [main, ("fusion", "stable"), ("fusion", "turnover_control"), ("ridge", "daily"),
             ("tree", "ridge"), ("network", "ungated"), ("fusion", "ridge"), ("value", "ridge"),
             ("risk", "equal_risk"), ("risk", "fusion"), ("larger", "fusion"), ("liquid", "fusion"),
             ("weekly", "fusion"), ("direct", "fusion")]
    draws = {k: sharpe(v.to_numpy()[ix]) for k,v in returns.items()}
    point = {k: float(sharpe(v)) for k,v in returns.items()}
    deltas = np.array([point[a] - point[b] for a,b in pairs])
    sample = np.column_stack([draws[a] - draws[b] for a,b in pairs])
    errors = np.abs(sample - deltas).max(axis=1)
    width = np.quantile(errors, .95)
    records = []
    for i, (a,b) in enumerate(pairs):
        lo, hi = np.quantile(sample[:,i], [.025, .975])
        excess = returns[a]-returns[b]
        sigma = excess.std()
        records.append(dict(model=a, control=b, delta=deltas[i], lo=lo, hi=hi, sim_lo=deltas[i]-width,
                            sim_hi=deltas[i]+width, adjusted_p=(1+(errors>=abs(deltas[i])).sum())/(len(ix)+1),
                            excess_pa=excess.mean()*252, information=excess.mean()*np.sqrt(252)/sigma if sigma>1.e-14 else np.nan))
    return pd.DataFrame(records)


def replay(m, basic, scores, policies, delay, multiplier, cap, keep=False, selector=selection):
    cfg = Assumptions(capital=10_000_000., band=0., adv_fraction=cap)
    books = {p.key: Book(len(m.symbols), cfg, multiplier) for p in policies}
    if len(books) != len(policies):
        raise ValueError("Repeated policy")
    decisions = clocks(m.dates).set_index("t")
    rosters = {k: f for k,f in scores.groupby("t", sort=True)}
    for t, day in sessions(m, basic, delay):
        monthly = t in decisions.index and decisions.at[t, "month"]
        weekly = t in decisions.index and decisions.at[t, "week"]
        for policy in policies:
            book = books[policy.key]
            target = None
            rebalance = weekly if policy.weekly else monthly
            if rebalance:
                target = selector(rosters[t], policy, book.shares, m.symbols)
            book.step(day, target, record=keep)
    paths = pd.concat([book.result().assign(model=k) for k, book in books.items()]).reset_index()
    if not keep:
        return paths, None
    fields = ["date", "sid", "order", "filled", "value", "fee"]
    trades = pd.concat([pd.DataFrame(book.trades, columns=fields).assign(model=k)
                        for k, book in books.items()], ignore_index=True)
    for name, book in books.items():
        own = trades.loc[trades.model == name]
        if not np.isclose(own.fee.sum(), book.result().fee.sum()):
            raise ArithmeticError("Fee reconciliation failed")
    return paths, trades


def run(root, daily, report):
    m = Market(root)
    basic = daily / "stock_basic.parquet"
    meta = json.loads((root / "calendar.json").read_text(encoding="utf8"))
    if digest(basic) != meta["daily"]["stock_basic"]:
        raise ValueError("Delisting data changed")
    scores = panel(root, m)
    paths, stats, annual = [], [], []
    for scenario, clock, multiplier, cap in SCENARIOS:
        standard = scenario == "regular"
        policies = STRATEGIES if standard else tuple(x for x in STRATEGIES if x.key in (
            "equal", "stable", "turnover_control", "fusion", "larger", "risk", "liquid", "weekly"))
        curves, trades = replay(m, basic, scores, policies, clock, multiplier, cap, keep=standard)
        paths.append(curves.assign(scenario=scenario))
        if standard:
            trades.to_parquet(root / "transactions.parquet", compression="zstd", index=False)
            paired = pairing(curves)
        for key, frame in curves.groupby("model", sort=False):
            f = frame.set_index("date")
            stats.append(dict(scenario=scenario, model=key, **statistics(f),
                              recent=float(sharpe(f.ret[f.index.year >= 2025])),
                              without_2024=float(sharpe(f.ret[f.index.year != 2024]))))
            if standard:
                for year, sample in f.groupby(f.index.year):
                    annual.append(dict(model=key, year=year, **statistics(sample)))
        print("scenario", scenario, len(curves), flush=True)
    ledger = pd.concat(paths, ignore_index=True)
    ledger.to_parquet(root / "portfolio.parquet", compression="zstd", index=False)
    summary = pd.DataFrame(stats)
    report.mkdir(exist_ok=True, parents=True)
    for prefix, data in (("portfolios", summary), ("portfolio_years", pd.DataFrame(annual)),
                         ("portfolio_pairs", paired)):
        data.to_csv(report / (prefix + ".csv"), index=False, float_format="%.8f")
    print(summary.query("scenario=='regular'")[["model", "annual", "sharpe", "drawdown", "turnover",
                                               "exposure", "recent", "without_2024"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--daily", type=Path, default=DAILY)
    args = parser.parse_args()
    run(args.root, args.daily, args.report)
