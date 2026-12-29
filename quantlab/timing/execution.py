"""Cash-only A-share simulator. Signal, fill, mark and settlement have separate clocks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .inputs import FILL, LATE

LOT = 100


@dataclass(frozen=True)
class Assumptions:
    capital: float = 1_000_000
    commission_bp: float = 2.5
    minimum: float = 5
    slippage_bp: float = 5
    impact_bp: float = 20
    minute_fraction: float = .05
    adv_fraction: float = .01
    band: float = .04

    def __post_init__(self):
        if not (self.capital > 0 and 0 <= self.band < 1 and 0 < self.minute_fraction <= 1 and 0 < self.adv_fraction <= 1):
            raise ValueError("Invalid capital, band or capacity")
        if min(self.commission_bp,self.minimum,self.slippage_bp,self.impact_bp) < 0:
            raise ValueError("Negative fees")


def cost(traded, adv, tax, cfg):
    if not traded:
        return 0.
    size = abs(traded)
    commission = max(cfg.minimum, cfg.commission_bp*size/10000)
    bps = cfg.slippage_bp + (tax if traded < 0 else 0) + cfg.impact_bp*math.sqrt(size/adv)
    return commission + size*bps/10000


def adjust(shares, cash, reference, ratio):
    """Equivalent reinvestment at the ex-rights reference, fractional residue in cash."""
    if not shares or ratio == 1:
        return shares, cash
    if not math.isfinite(reference) or reference <= 0 or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Missing corporate-action reference")
    new = shares*ratio
    return math.floor(new), cash + (new-math.floor(new))*reference


def order(shares, cash, price, weight, band):
    if not np.isfinite(weight) or not np.isfinite(price) or price <= 0:
        return 0
    if not 0 <= weight <= 1:
        raise ValueError("Forbidden exposure")
    nav = cash + shares*price
    gap = weight - shares*price/nav
    if weight == 0:
        return -shares
    if abs(gap) <= band:
        return 0
    return math.trunc(gap*nav/price/LOT)*LOT


def execute(request, shares, cash, price, volume, flag, reference, adv, limit, tax, multiplier, cfg):
    """One net order per day. The caller has not subscribed to tomorrow's inventory."""
    if request == 0:
        return 0, 0., "none"
    if request < -shares:
        raise ValueError("Uncovered sale")
    if not all(math.isfinite(x) and x > 0 for x in (price,volume,reference,adv)) or not math.isfinite(flag) or int(flag)&33:
        return 0, 0., "unavailable"
    move = price/reference - 1.
    if (request > 0 and move >= limit) or (request < 0 and move <= -limit):
        return 0, 0., "limit"
    qty = max(0, volume-(100 if int(flag)&4 else 0))
    capacity = min(cfg.minute_fraction*qty,cfg.adv_fraction*adv/price)
    lots = int(capacity//LOT)*LOT
    if request < 0:
        filled = -shares if request == -shares and capacity >= shares else -min(lots,-request)
    else:
        filled = min(lots,request,math.floor(cash/price/LOT)*LOT)
    fee = cost(filled*price,adv,tax,cfg)*multiplier
    while filled > 0 and filled*price+fee > cash:
        filled -= LOT
        fee = cost(filled*price,adv,tax,cfg)*multiplier
    if not filled or cash - filled*price - fee < -1e-8:
        return 0, 0., "capacity"
    return filled, fee, "full" if filled == request else "partial"


def tradable(d):
    return (d.coverage.eq(30) & d.traded.ge(20) & d.px600.gt(0) & d.factor.notna() & d.is_st.notna())


class Ledger:
    def __init__(self, code, d, start, fill=FILL, cfg=Assumptions()):
        if d.index.has_duplicates or not d.index.is_monotonic_increasing or fill not in (FILL, LATE):
            raise ValueError("Chronological unique sessions and locked execution clocks required")
        self.cfg = cfg
        self.index = d.loc[start:].index
        if not len(self.index):
            raise ValueError("Empty test period")
        ratio = d.factor.ffill().pct_change(fill_method=None).fillna(0)+1
        reference = d.close.ffill().shift()/ratio
        adv = d.amount.rolling(20,min_periods=15).mean().shift()
        limit = np.where((d.index >= "2020-08-24") & code.startswith("30"),.198,.098)
        st = d.is_st.astype('boolean').fillna(True).astype(bool)
        known = tradable(d)
        contract = pd.DataFrame(dict(ratio=ratio, reference=reference, mark=d.close.ffill(), st=st, ok=known, now=d.px600,
            price=d[f"px{fill}"], quantity=d[f"qty{fill}"], flag=d[f"flags{fill}"], adv=adv,
            limit=np.where(st & (limit < .1),.048,limit), tax=np.where(d.index >= "2023-08-28",5.,10.)),index=d.index)
        self.schedule = list(contract.loc[start:].itertuples(index=False,name=None))

    def run(self, weights, multiplier=1.):
        if multiplier < 0:
            raise ValueError("Negative fee multiplier")
        if isinstance(weights,pd.Series):
            if not self.index.isin(weights.index).all():
                raise ValueError("Incomplete schedule")
            weights = weights.reindex(self.index).to_numpy()
        else:
            weights = np.broadcast_to(weights, len(self.index))
        cash, held, last_nav = self.cfg.capital, 0, self.cfg.capital
        rows = []
        for w, clock in zip(weights,self.schedule,strict=True):
            ratio, ref, mark, st, ok, now, price, qty, flag, adv, limit, tax = clock
            held, cash = adjust(held,cash,ref,ratio)
            # The order size is fixed at 10:00. Capacity can only reduce the fill.
            request = order(held,cash,now,0 if st else w,self.cfg.band) if ok else 0
            fill, fee, reason = execute(request,held,cash,price,qty,flag,ref,adv,limit,tax,multiplier,self.cfg)
            spent = fill*price if fill else 0.
            cash -= spent + fee
            held += fill
            if min(cash,held) < -1e-7 or (held and not (mark > 0)):
                raise ArithmeticError("Cash, inventory or mark invariant")
            equity = held*mark if held else 0.
            nav = equity + cash
            rows.append((nav/self.cfg.capital,nav/last_nav-1,equity/nav,w,request,fill,fee,abs(spent)/last_nav,
                         held,cash, (fill*(mark-price)/last_nav if fill else 0.), fee/last_nav,reason if ok else "no_signal_clock"))
            last_nav = nav
        return pd.DataFrame(rows, index=self.index, columns="nav ret exposure target request fill fee turnover shares cash fill_to_close cost_fraction status".split())
