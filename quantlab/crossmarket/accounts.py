"""Independent single-stock accounts. No capital transfers, margin or short positions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..signal_quality import RF
from ..timing.execution import Assumptions

METHODS = ("half", "equity", "fusion", "network", "turnover_control", "trim")


def allocation(frame, count, trim, *, extra=()):
    """Map a relative score to three inventory levels and a separate exit hysteresis."""
    if frame.sid.duplicated().any() or (frame.sid < 0).any() or (frame.sid >= count).any():
        raise ValueError("Repeated or invalid ticker index")
    if len(set(METHODS+extra)) != len(METHODS)+len(extra):
        raise ValueError("Duplicate account name")
    goals = np.zeros((len(METHODS)+len(extra), count))
    ids = frame.sid.to_numpy(int)
    goals[0, ids], goals[1, ids] = .50, .90
    for i, name in enumerate((*METHODS, *extra)):
        if name in ("half", "equity", "trim"):
            continue
        rank = frame[name].to_numpy(dtype=float)
        if not np.isfinite(rank).all() or (abs(rank) > 1.).any():
            raise ValueError("Missing or out-of-range centered percentile")
        goals[i, ids] = np.where(rank <= -.6, .10, np.where(rank >= .6, .90, .50))
    current = frame.fusion.to_numpy()
    state = np.zeros(count, dtype=bool)
    state[ids] = (current <= -.6) | ((current < 0) & trim[ids])
    goals[METHODS.index("trim"), ids] = np.where(state[ids], .10, .55)
    return goals, state


def costs(value, adv, tax, cfg, multiplier):
    money = abs(value)
    commission = np.maximum(cfg.minimum, cfg.commission_bp * money / 10000)
    rate = cfg.slippage_bp + tax * (value < 0) + cfg.impact_bp * np.sqrt(money / adv)
    return np.where(money > 0, multiplier * (commission + rate * money / 10000), 0.)


def trade(q, cash, day, cfg, multiplier, volume=None):
    """One stock per account, so each account can spend only its own cash."""
    lot = day.lot
    px = np.where(np.isfinite(day.execution) & (day.execution > 0), day.execution, 1.)
    known = np.isfinite(day.adv) & (day.adv > 0) & (day.execution > 0) & np.isfinite(day.execution)
    adv = np.where(known, day.adv, 1.)
    allowed = known & np.where(q > 0, day.buy, day.sell)
    limit = np.floor(cfg.adv_fraction * adv / px / lot).astype(np.int64) * lot
    if volume is not None:
        if not (np.isfinite(volume) & (volume >= 0)).all():
            raise ValueError("Invalid volume")
        available = np.floor(volume * cfg.minute_fraction / lot).astype(np.int64) * lot
        limit = np.minimum(limit, available)
    qty = np.where(allowed, np.clip(q, -limit, limit), 0)
    affordable = np.floor(np.maximum(cash, 0.) / px / lot).astype(np.int64) * lot
    qty = np.minimum(qty, affordable)
    while True:
        value = qty * px
        fee = costs(value, adv, day.tax, cfg, multiplier)
        over = value + fee > cash + 1e-8
        if not over.any():
            return qty, value, fee
        qty = np.where(over, np.maximum(0, qty - lot), qty)


class Accounts:
    def __init__(self, names, strategies=len(METHODS), cfg=None, multiplier=1.):
        self.cfg = cfg or Assumptions(capital=1_000_000., band=0.)
        if not np.isfinite(multiplier) or multiplier < 0:
            raise ValueError("Invalid cost multiplier")
        self.multiplier = multiplier
        shape = strategies, names
        self.cash = np.full(shape, float(self.cfg.capital))
        self.shares = np.zeros(shape, dtype=np.int64)
        self.pending = np.zeros(shape, dtype=bool)
        self.nav = self.cash.copy()
        self.peak = self.nav.copy()
        self.days = np.zeros(names, dtype=int)
        self.active = np.zeros(names, dtype=bool)
        self.metrics = {field: np.zeros(shape, dtype=float) for field in (
            "total", "squares", "drawdown", "fee", "turnover", "exposure", "buys", "sells",
            "blocked", "partial", "gain", "loss")}
        self.last_day = None

    def step(self, day, target=None, volume=None):
        if self.last_day is not None and self.last_day >= day.date:
            raise ValueError("One directional decision per stock and session")
        self.last_day = day.date
        if target is not None:
            if target.shape != self.shares.shape or not ((target >= 0.) & (target <= 1.)).all():
                raise ValueError("Weights must be finite fractions")
            self.active |= (target > 0).any(axis=0) & ~day.terminal
        running = self.active.copy()
        self.days += running
        adjusted = day.ratio * self.shares
        integer = np.floor(adjusted).astype(np.int64)
        if np.any((self.shares > 0) & ~(day.prior > 0)):
            raise ArithmeticError("No reference price")
        self.cash += (adjusted - integer) * np.where(day.prior > 0, day.prior, 0.)
        self.shares = np.where(day.terminal, 0, integer)
        if target is not None:
            self.pending = (target == 0) & (self.shares > 0)
        self.pending |= day.forced & (self.shares > 0)
        px = np.where(day.signal > 0, day.signal, 1.)
        before = self.cash + px * self.shares
        if target is not None:
            desired = (target * before / px - self.shares) / day.lot
            q = np.where(day.signal > 0, np.trunc(desired).astype(np.int64) * day.lot, 0)
        else:
            q = np.zeros_like(self.shares)
        q = np.where(self.pending, -self.shares, q)
        q = np.where(running & ~day.terminal, q, 0)
        if np.any(q < -self.shares):
            raise ArithmeticError("Short or unavailable inventory")
        qty, value, fee = trade(q, self.cash, day, self.cfg, self.multiplier, volume)
        self.shares += qty
        self.cash -= value + fee
        self.pending &= self.shares > 0
        if np.any((self.shares > 0) & ~(day.mark > 0)):
            raise ArithmeticError("Missing end-of-day price")
        nav = self.cash + np.where(day.mark > 0, day.mark, 0.) * self.shares
        if (np.any(self.cash < -1.e-6) or np.any(self.shares < 0) or np.any(nav <= 0)
                or not np.isfinite(nav).all()):
            raise ArithmeticError("Invalid account balance")
        self.peak = np.maximum(self.peak, nav)
        ret = nav/self.nav - 1.
        stats = self.metrics
        stats["total"] += ret * running
        stats["squares"] += ret**2 * running
        stats["drawdown"] = np.minimum(stats["drawdown"], nav / self.peak - 1)
        stats["fee"] += fee
        stats["turnover"] += abs(value) / self.nav
        stats["exposure"] += (1. - self.cash / nav) * running
        stats["buys"] += qty > 0
        stats["sells"] += qty < 0
        stats["blocked"] += (q != 0) & (qty == 0)
        stats["partial"] += (q != qty) & (qty != 0)
        stats["gain"] += np.maximum(0., nav-self.nav)
        stats["loss"] += np.minimum(0., nav-self.nav)
        self.nav = nav
        self.active &= ~day.terminal
        return qty, value, ret

    def summary(self, names, methods=METHODS):
        s = self.metrics
        den = np.maximum(1., self.days)
        var = (s["squares"] - s["total"]**2 / den) / np.maximum(1., self.days - 1)
        sd = np.sqrt(np.maximum(0, var))
        ratio = (s["total"] / den - RF) * np.sqrt(252) / np.where(sd > 1.e-10, sd, np.nan)
        records = []
        for i, key in enumerate(methods):
            report = {k: v[i] for k,v in s.items() if k not in ("exposure", "total", "squares")}
            frame = pd.DataFrame(dict(method=key, symbol=names, days=self.days, sharpe=ratio[i],
                                      net=self.nav[i]/self.cfg.capital-1, exposure=s["exposure"][i]/den, **report))
            records.append(frame.loc[frame.days > 0])
        return pd.concat(records, ignore_index=True)
