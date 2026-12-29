"""Cash, corporate actions, fills and terminal marks for synchronized A-share portfolios."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..timing.execution import Assumptions, cost
from . import END, FIRST
from .signals import limit_band, restrictions


@dataclass(frozen=True)
class Session:
    date: pd.Timestamp
    signal: np.ndarray
    execution: np.ndarray
    buy: np.ndarray
    sell: np.ndarray
    prior: np.ndarray
    mark: np.ndarray
    ratio: np.ndarray
    adv: np.ndarray
    forced: np.ndarray
    terminal: np.ndarray
    lot: np.ndarray
    tax: float


def last_dates(basic, symbols):
    """Out dates are used only to account for assets still held at termination."""
    if basic.stock_code.duplicated().any():
        raise ValueError("Ambiguous delisting table")
    end = pd.to_datetime(basic.set_index("stock_code").out_date, errors="raise")
    end = end.where(end <= pd.Timestamp(END))
    return end.reindex(symbols.str[2:]).to_numpy(dtype="datetime64[D]")


def sessions(m, basic: Path, delay="p1010", first=FIRST):
    if delay not in ("p1010", "p1030"):
        raise ValueError("Unrecognized execution clock")
    out = last_dates(pd.read_parquet(basic), m.symbols)
    start = m.dates.searchsorted(first)
    if start < 20 or start >= len(m.dates):
        raise ValueError("Invalid simulation start")
    count = len(m.symbols)
    lot = np.where(m.symbols.str.startswith("SH68"), 200, 100)
    previous = np.full(count, np.nan)
    prior_factor = np.full(count, np.nan)
    last_st = np.full(count, 2)
    adv = np.full(count, np.nan)
    for i in range(start):
        previous = np.where(m.close[i] > 0, m.close[i], previous)
        prior_factor = np.where(m.factor[i] > 0, m.factor[i], prior_factor)
        last_st = np.where(m.st[i] < 2, m.st[i], last_st)
    for t in range(start, len(m.dates)):
        day = m.dates[t]
        current = np.where(m.factor[t] > 0, m.factor[t], prior_factor)
        ratio = current / np.where(prior_factor > 0, prior_factor, current)
        ratio = np.where(np.isfinite(ratio), ratio, 1.)
        ref = previous / ratio
        mark = np.where(m.close[t] > 0, m.close[t], ref)
        status = m.st[t]
        band = limit_band(m.symbols, m.dates[t:t+1], status[None, :])[0]
        price = getattr(m, delay)[t].astype(float)
        buy, sell = restrictions(price, ref, band, status)
        prior_amount = m.amount[t-20:t]
        valid = np.isfinite(prior_amount)
        n = valid.sum(axis=0)
        mean = np.where(valid, prior_amount, 0.).sum(axis=0, dtype=float) / np.maximum(n, 1)
        adv = np.where(n > 0, mean, adv)
        terminal = out <= np.datetime64(day, "D")
        yield t, Session(day, m.p1000[t].astype(float), price, buy & ~terminal, sell & ~terminal,
                         ref, mark, ratio, adv, last_st == 1, terminal, lot,
                         5. if day >= pd.Timestamp("2023-08-28") else 10.)
        previous, prior_factor = mark, current
        last_st = np.where(status < 2, status, last_st)


def alter(shares, ids, ref, ratio):
    """Reinvest at the adjusted reference. Credit a fractional residue as cash."""
    changed = ids[ratio[ids] != 1.]
    if not len(changed):
        return 0.
    if not (np.isfinite(ref[changed]) & (ref[changed] > 0) & (ratio[changed] > 0)).all():
        raise ArithmeticError("Missing reference for held corporate action")
    adjusted = shares[changed] * ratio[changed]
    shares[changed] = np.floor(adjusted).astype(np.int64)
    return float((adjusted - shares[changed]) @ ref[changed])


def size_order(shares, wealth, price, lot, weight):
    """Compute the request at the decision price. Never resize it using a later quote."""
    if not 0 <= weight <= 1 or wealth <= 0 or shares < 0:
        raise ValueError("Invalid target")
    if weight == 0:
        return -shares
    if not np.isfinite(price) or price <= 0:
        return 0
    difference = weight * wealth / price - shares
    return int(difference / lot) * lot


def fill(qty, cash, j, day, cfg, multiplier):
    """Capacity is a trailing turnover proxy. No per-minute quantity is inferred."""
    if not qty or not (day.buy[j] if qty > 0 else day.sell[j]):
        return 0, 0.
    p, lot, adv = day.execution[j], day.lot[j], day.adv[j]
    if not np.isfinite(adv) or adv <= 0:
        return 0, 0.
    max_shares = int(cfg.adv_fraction * adv / p / lot) * lot
    if abs(qty) > max_shares:
        qty = max_shares if qty > 0 else -max_shares
    if qty > 0:
        qty = min(qty, int(max(cash, 0.) / p / lot) * lot)
    while qty:
        value = qty * p
        fees = multiplier * cost(value, adv, day.tax, cfg)
        if value + fees <= cash + 1e-8:
            return int(qty), float(fees)
        if qty < 0:
            break
        qty -= lot
    return 0, 0.


class Book:
    """Daily sell-first queue. Unfilled liquidations stay outstanding until a new target."""
    def __init__(self, names, cfg=None, multiplier=1.):
        self.cfg = cfg or Assumptions(capital=10_000_000., band=0.)
        if not (np.isfinite(multiplier) and multiplier >= 0):
            raise ValueError("Bad costs")
        self.multiplier = multiplier
        self.shares = np.zeros(names, dtype=np.int64)
        self.pending = set()
        self.cash = self.previous = self.cfg.capital
        self.rows = []
        self.trades = []
        self.children = []

    def _match(self, day, requests, record):
        turnover = fees = 0.
        bought = sold = blocked_buy = blocked_sell = partial = 0
        for j, qty in sorted(requests, key=lambda item: item[1] > 0):
            traded, fee = fill(qty, self.cash, j, day, self.cfg, self.multiplier)
            if not traded:
                blocked_buy += int(qty > 0)
                blocked_sell += int(qty < 0)
                continue
            if abs(traded) > abs(qty) or traded * qty < 0 or traded < -self.shares[j]:
                raise ArithmeticError("Invalid fill or sale above opening inventory")
            value = traded * day.execution[j]
            self.cash -= value + fee
            self.shares[j] += traded
            turnover += abs(value)
            fees += fee
            bought += int(traded > 0)
            sold += int(traded < 0)
            partial += int(qty != traded)
            if record:
                self.trades.append((day.date, int(j), qty, traded, value, fee))
        return dict(turnover=turnover/self.previous, fee=fees, buys=bought, sells=sold,
                    blocked_buy=blocked_buy, blocked_sell=blocked_sell, partial=partial)

    def step(self, day, target=None, record=False, router=None):
        if self.rows and self.rows[-1]["date"] >= day.date:
            raise ValueError("Sessions must be strictly ordered")
        before = self.previous
        ids = np.flatnonzero(self.shares)
        self.cash += alter(self.shares, ids, day.prior, day.ratio)
        expired = ids[day.terminal[ids]]
        written = float(self.shares[expired] @ day.prior[expired])
        self.shares[expired] = 0
        ids = np.flatnonzero(self.shares)
        marks = np.where(day.signal[ids] > 0, day.signal[ids], day.prior[ids])
        if not np.isfinite(marks).all():
            raise ArithmeticError("No pre-trade mark for inventory")
        wealth = self.cash + self.shares[ids] @ marks
        if target is not None:
            if not all(np.isfinite(v) and 0 <= v <= 1 for v in target.values()) or sum(target.values()) > 1+1.e-10:
                raise ValueError("No negative or levered allocations")
            if any(j < 0 or j >= len(self.shares) for j in target):
                raise ValueError("Unknown security ID")
            self.pending = set(ids).difference(target)
            orders = dict(target)
        else:
            orders = {}
        self.pending.update(ids[day.forced[ids]])
        orders.update(dict.fromkeys(sorted(self.pending), 0.))
        requests = []
        for j, w in orders.items():
            if day.terminal[j]:
                continue
            if w == 0 and self.shares[j]:
                self.pending.add(j)
            qty = size_order(self.shares[j], wealth, day.signal[j], day.lot[j], w)
            if qty:
                requests.append((j, qty))
        fills = (self._match(day, requests, record) if router is None
                 else router.match(self, day, requests, record))
        self.pending = {j for j in self.pending if self.shares[j] > 0}
        held = np.flatnonzero(self.shares)
        investments = self.shares[held] * day.mark[held]
        nav = self.cash + investments.sum()
        if not (np.isfinite(nav) and nav > 0 and self.cash >= -1.e-6 and (self.shares[held] > 0).all()):
            raise ArithmeticError("Invalid self-financing book")
        self.rows.append(dict(date=day.date, ret=nav/before-1, nav=nav/self.cfg.capital, **fills,
                              exposure=1-self.cash/nav, cash=self.cash, holdings=len(held),
                              biggest=investments.max(initial=0.)/nav,
                              pending=len(self.pending), writeoffs=len(expired), lost=written,
                              rebalance=int(target is not None)))
        self.previous = nav

    def result(self):
        return pd.DataFrame(self.rows).set_index("date")
