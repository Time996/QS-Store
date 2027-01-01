"""Order-by-order replay of frozen targets. This module cannot submit orders."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..brokerage import STANDARD, effective
from ..timing.execution import Assumptions
from .book import Book, sessions
from .enhancement import Check
from .route import Route
from .v5_calendar import FIRST, LAST
from .windows import CELLS


@dataclass(frozen=True)
class Case:
    model: str
    scenario: str = "standard"
    capital: int = 1_000_000
    participation: float = .05
    costs: float = 1.
    equal: bool = False

    @property
    def key(self):
        return self.model, self.scenario


def cases(plans):
    for model in sorted(plans):
        yield Case(model)
        if model.startswith("quarterly_"):
            yield Case(model, "equal_names", equal=True)
            yield Case(model, "double", costs=2.)
            yield Case(model, "thin", participation=.01)
            yield Case(model, "large", capital=10_000_000)


def decisions(dates, symbols, plan, equal=False):
    """Translate close-of-day weights to the next exchange session, even over holidays."""
    targets = {}
    if not dates.is_unique or not dates.is_monotonic_increasing or not symbols.is_unique:
        raise ValueError("Bad axes")
    for stamp, w in plan.items():
        t = dates.get_indexer([stamp])[0]+1
        idx = symbols.get_indexer(w.index)
        if (not 0 < t < len(dates) or not len(w) or not w.index.is_unique or (idx < 0).any()
                or (w <= 0).any() or not np.isfinite(w).all() or abs(w.sum()-1.) > 1.e-9):
            raise ValueError("Inconsistent close allocation")
        values = np.full(len(w), 1./len(w)) if equal else w.to_numpy()
        targets[int(t)] = dict(zip(map(int, idx), map(float, values), strict=True))
    return targets


def replay(m, store, plans, basic, *, experiments=None):
    experiments = list(cases(plans) if experiments is None else experiments)
    target, books, checks, configs, trades = {}, {}, {}, {}, {}
    for case in experiments:
        key = case.key
        target[key] = decisions(m.dates, m.symbols, plans[case.model], case.equal)
        configs[key] = Assumptions(capital=case.capital, band=0., minute_fraction=case.participation)
        book = Book(len(m.symbols), configs[key], case.costs)
        books[key], checks[key], trades[key] = book, Check(book, STANDARD), []
    start = int(m.dates.get_loc(pd.Timestamp(FIRST)))+1
    stop = int(m.dates.get_loc(pd.Timestamp(LAST)))
    if min(min(schedule) for schedule in target.values()) != start or (
            any(min(schedule) != start or max(schedule) > stop for schedule in target.values())):
        raise ValueError("Targets do not span the intended experiment")
    for t, day in sessions(m, basic, first=m.dates[start]):
        if t > stop:
            break
        router = Route.for_session(m, store, t, day)
        for case in experiments:
            key = case.key
            book, check = books[key], checks[key]
            book.cfg = effective(configs[key], day.date, STANDARD)
            book.step(day, target[key].get(t), record=True, router=router)
            trades[key].extend((t, j, order, qty) for _, j, order, qty, _, _ in book.trades)
            check.update(book, day, router)
    paths, audits = {}, []
    for case in experiments:
        key = case.key
        curve = books[key].result()
        check = checks[key]
        fees = check.costs.totals()
        if (not curve.index.equals(m.dates[start:stop+1]) or check.fills != curve.children.sum()
                or check.parents != len(trades[key]) or check.parents != curve.buys.sum()+curve.sells.sum()
                or abs(curve.fee.sum()-fees["fees"]) > .001 or curve.rebalance.sum() != len(target[key])):
            raise ArithmeticError("Incomplete cash reconstruction")
        audits.append(dict(model=case.model, scenario=case.scenario, capital=case.capital,
                           children=check.fills, parents=check.parents, max_error=check.error,
                           min_cash=check.minimum, max_participation=check.peak, **fees))
        paths[key] = curve
    return paths, trades, pd.DataFrame(audits)


def marks(m, store):
    """Use only the last minute in the simulated window. No forward fill of missing quotes."""
    stop = int(m.dates.get_loc(pd.Timestamp(LAST)))+1
    prices = np.full((stop, len(m.symbols)), np.nan)
    values = store.fen[:stop-store.start, :, CELLS.index(615)]*.01
    adjusted = values*m.factor[store.start:stop]
    prices[store.start:] = np.where(adjusted > 0., adjusted, np.nan)
    return prices


def directions(curve, completed, price, h):
    """Count each executed stock-day once. Coverage and hit denominators are distinct."""
    if h < 1 or len(curve) < 1:
        raise ValueError("Need a positive horizon and a funded period")
    records = np.asarray(completed, dtype=np.int64).reshape(-1, 4)
    if len(records) and (np.any(records[:, :2] < 0) or np.any(records[:, 1] >= price.shape[1])
                         or np.any(records[:, 0] >= len(price)) or np.any(records[:, 2]*records[:, 3] <= 0)
                         or len(np.unique(records[:, :2], axis=0)) != len(records)):
        raise ValueError("Invalid parent fills")
    for label, sign, count, blocked in (("buy", 1, "buys", "blocked_buy"),
                                        ("reduce", -1, "sells", "blocked_sell")):
        t, j, _, _ = records[records[:, 3]*sign > 0].T
        if len(t) != curve[count].sum():
            raise ValueError("Unreconciled action count")
        ready = t+h < len(price)
        begin = price[t[ready], j[ready]]
        end = price[t[ready]+h, j[ready]]
        seen = np.isfinite(begin) & np.isfinite(end) & (end > 0.) & (begin > 0.)
        returns = (end[seen] / begin[seen] - 1.)*sign
        requested = int(len(t)+curve[blocked].sum())
        yield dict(side=label, horizon=h, submitted=requested, filled=len(t),
                   filled_days=len(np.unique(t)), days=len(curve), day_coverage=len(np.unique(t))/len(curve),
                   fill_rate=len(t)/requested if requested else np.nan,
                   censored=int((~ready).sum()), unpriced=int((~seen).sum()),
                   scored=len(returns), flat=int((returns == 0.).sum()), hits=int((returns > 0.).sum()),
                   hit=float((returns > 0.).mean()) if len(returns) else np.nan,
                   signed_move=float(returns.mean()) if len(returns) else np.nan)
