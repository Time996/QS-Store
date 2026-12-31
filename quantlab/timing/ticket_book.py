"""Ten-minute execution plans chosen before observing any fill on the current day."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..brokerage import Audit, STANDARD
from .dual_clock import AM
from .execution import LOT, Assumptions, adjust, execute, order
from .growth_book import GrowthBook

LOOKBACK = 20
START = AM + 6
WIDTH = 10
POLICIES = ("all", "one", "trim")
BREAK_EVEN = STANDARD.minimum * 10_000 / STANDARD.commission_bp


def prior_capacity(grid, fraction):
    """Forecast each slot from prior exchange sessions, treating unusable activity as zero."""
    if (not grid.dates.is_unique or not grid.dates.is_monotonic_increasing or not 0. < fraction <= 1.):
        raise ValueError("Need ordered sessions and a valid participation limit")
    slot = slice(START, START + WIDTH)
    volume, raw_flags, price = (field[:, slot] for field in (grid.quantity, grid.flag, grid.price))
    flags = np.where(np.isfinite(raw_flags), raw_flags, 1).astype(np.int64)
    valid = np.isfinite(price) & (price > 0) & np.isfinite(volume) & (volume > 0) & ((flags & 33) == 0)
    usable = np.where(valid, np.maximum(0., volume - LOT * ((flags & 4) != 0)), 0.)
    typical = pd.DataFrame(usable, index=grid.dates).shift().rolling(LOOKBACK).median()
    return np.floor(typical.to_numpy() * fraction / LOT) * LOT


def choose(parent, price, forecast, policy, *, protected=False):
    """Freeze all ten permissions from the 10:00 parent, price and lagged lot estimates."""
    if policy not in POLICIES or np.shape(forecast) != (WIDTH,):
        raise ValueError("Unknown ticket policy or clock")
    enabled = np.ones(WIDTH, dtype=bool)
    if policy == "all" or protected or not parent or not np.isfinite(forecast).all():
        return enabled
    slots = np.asarray(forecast)
    if not math.isfinite(price) or price <= 0 or (slots < 0).any() or (slots % LOT != 0).any():
        raise ValueError("Bad 10:00 quote or estimated lots")
    remaining = slots.sum()
    for j in np.argsort(slots[1:-1], kind="stable") + 1:
        if min(abs(parent), slots[j]) * price >= BREAK_EVEN or remaining - slots[j] < abs(parent):
            break
        enabled[j] = False
        remaining -= slots[j]
        if policy == "one":
            break
    return enabled


class TicketBook(GrowthBook):
    """Use the frozen cash schedule and fill rules, changing only preselected minute access."""

    def __init__(self, code, d, grid, start, cfg=Assumptions()):
        super().__init__(code, d, grid, start, minutes=WIDTH, delay=6, cfg=cfg)
        self.capacity = prior_capacity(grid, cfg.minute_fraction)[self.offset:]

    def route(self, target, policy, multiplier=1., *, anchor=None):
        """An optional all-minute account supplies yesterday's balances for isolated attribution."""
        if (policy not in POLICIES or not isinstance(target, pd.Series) or not self.index.equals(target.index)
                or ((target < 0) | (target > 1)).any()):
            raise ValueError("Expected a bounded target on every session and a fixed ticket policy")
        if anchor is not None:
            if not self.index.equals(anchor.index) or anchor.planned.ne(0).any():
                raise ValueError("Anchor must be an all-minute account on the same dates")
            prior_cash = anchor.cash.to_numpy()
            prior_shares = anchor.shares.to_numpy()
        g = self.grid
        prev = cash = self.cfg.capital
        shares = 0
        rows = []
        for pos, (slot, weight) in enumerate(zip(self.schedule, target.to_numpy(dtype=float), strict=True)):
            ratio, reference, mark, adv, st, limit, tax, ready, _ = slot
            if anchor is not None and pos:
                cash = prior_cash[pos - 1]
                shares = int(prior_shares[pos - 1])
                prev = cash + (shares * self.schedule[pos - 1][2] if shares else 0.)
            shares, cash = adjust(shares, cash, reference, ratio)
            initial = sellable = shares
            i = self.offset + pos
            now = g.price[i, AM]
            parent = order(shares, cash, now, 0. if st else weight, self.cfg.band) if ready else 0
            enabled = choose(parent, now, self.capacity[pos], policy, protected=st or parent == -shares)
            pending = parent
            skipped = 0
            day = self.index[pos]
            cfg = self.tariffs[pos]
            audit = Audit(self.cfg, multiplier=multiplier)
            for j, permitted in enumerate(enabled):
                if not pending:
                    break
                if not permitted:
                    skipped += 1
                    continue
                # Only after permission do the current quote, print size and flags bound execution.
                t = START + j
                px = g.price[i, t]
                if not (np.isfinite(px) and px > 0. and np.isfinite(adv)):
                    continue
                capacity = max(0., cfg.adv_fraction * adv - audit.turnover) / px
                request = pending if abs(pending) <= capacity else int(np.sign(pending)) * int(capacity // LOT) * LOT
                delta, fee, _ = execute(request, sellable, cash, px, g.quantity[i, t], g.flag[i, t],
                                        reference, adv, limit, tax, multiplier, cfg)
                if not delta:
                    continue
                value = delta * px
                audit.fill(value, adv, day, fee)
                cash -= value + fee
                sellable += min(delta, 0)
                shares += delta
                pending -= delta
                if min(cash, shares, sellable) < -1.e-7 or sellable > shares or audit.turnover > cfg.adv_fraction * adv + 1.e-7:
                    raise ArithmeticError("Invalid cash, settlement or liquidity")
            if shares and not mark > 0:
                raise ArithmeticError("Missing close")
            nav = cash + (shares * mark if shares else 0.)
            if not nav > 0 or shares != initial + parent - pending:
                raise ArithmeticError("Unreconciled position")
            parts = audit.totals()
            rows.append((nav / self.cfg.capital, nav / prev - 1., 1. - cash / nav, audit.turnover / prev,
                         audit.charged, audit.tickets, initial, shares, sellable, cash, parent, parent - pending,
                         audit.floor_hits, parts["commission"], parts["transfer"], parts["stamp"], parts["slippage"],
                         parts["impact"], audit.floor_cost, audit.charged / prev, audit.floor_cost / prev,
                         int((~enabled).sum()), skipped, int(sum(1 << j for j in np.flatnonzero(enabled)))))
            prev = nav
        columns = ("nav ret exposure turnover fee fills initial shares sellable cash am_order am_fill minima commission "
                   "transfer stamp slippage impact floor_cost fee_fraction floor_fraction planned removed mask")
        path = pd.DataFrame(rows, columns=columns.split(), index=self.index)
        if anchor is not None and not path[["initial", "am_order"]].equals(anchor[["initial", "am_order"]]):
            raise ValueError("The diagnostic must share initial inventory and parent requests")
        return path


def reconcile(actual, reference):
    """Reject even a single changed ticket, balance, daily return or cost component."""
    if not actual.index.equals(reference.index) or not len(actual):
        raise ValueError("Cannot compare different trading periods")
    for name in ("nav", "ret", "exposure", "turnover", "fee", "fills", "initial", "shares", "sellable", "cash",
                 "am_order", "am_fill", "minima", "commission", "transfer", "stamp", "slippage", "impact"):
        if not np.array_equal(actual[name].to_numpy(), reference[name].to_numpy()):
            raise ValueError(f"All-minute control differs on {name}")
