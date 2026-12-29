"""Clock-ordered A-share orders. The volume constraint is a realized fill assumption."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..timing.execution import cost
from .signals import limit_band, restrictions
from .windows import CELLS

TEN = tuple(range(606, 616))


@dataclass(frozen=True)
class Route:
    minutes: tuple
    price: np.ndarray
    capacity: np.ndarray
    buys: np.ndarray
    sales: np.ndarray

    @classmethod
    def for_session(cls, m, store, t, day, minutes=TEN):
        if (not minutes or tuple(minutes) != tuple(sorted(set(minutes))) or m.dates[t] != day.date
                or t < store.start or not set(minutes).issubset(CELLS)):
            raise ValueError("Invalid window clock")
        loc = [CELLS.index(s) for s in minutes]
        i = t-store.start
        px = store.fen[i][:,loc] * .01
        q = store.amounts[i][:,loc]
        st = m.st[t]
        band = limit_band(m.symbols, m.dates[t:t+1], st[None,:])[0]
        buy, sell = restrictions(px, day.prior[:,None], band[:,None], st[:,None])
        return cls(tuple(minutes), px, q, buy & ~day.terminal[:,None], sell & ~day.terminal[:,None])

    def match(self, book, day, requests, record):
        """Process a fixed signed parent once per name. Realize proceeds minute by minute."""
        cfg = book.cfg
        parents = sorted(requests, key=lambda pair: pair[1] > 0)
        if len({j for j,q in parents}) != len(parents):
            raise ValueError("Repeated order or direction")
        # Track value at the decision clock so that fill ratios never reward a price change.
        n = len(parents)
        qty, paid, fees = [0]*n, [0.]*n, [0.]*n
        count = 0
        peak = 0.
        demand, completed = [0., 0.], [0., 0.]
        active = []
        for index,(j,q) in enumerate(parents):
            mark = day.signal[j] if day.signal[j] > 0 else day.prior[j]
            if not (0 <= j < len(book.shares) and q and q >= -book.shares[j] and
                    math.isfinite(mark) and mark > 0 and (q % day.lot[j] == 0 or q == -book.shares[j])):
                raise ArithmeticError("Invalid quantity at submission")
            demand[int(q>0)] += abs(q)*mark
            if day.terminal[j] or not (day.adv[j] > 0 and math.isfinite(day.adv[j])):
                continue
            active.append((index,j,int(q),float(mark),int(day.lot[j]),float(day.adv[j])))
        for k, minute in enumerate(self.minutes):
            if not active:
                break
            later = []
            for index, j, q, mark, lot, adv in active:
                buy = q > 0
                allowed = self.buys[j,k] if buy else self.sales[j,k]
                rem = abs(q-qty[index])
                if allowed and self.capacity[j,k] > 0:
                    px = float(self.price[j,k])
                    volume = int(self.capacity[j,k])
                    if not (math.isfinite(px) and px > 0):
                        raise ArithmeticError("Invalid fill price")
                    # The ADV budget is shared across the entire trading date for this name.
                    budget = max(0., cfg.adv_fraction*adv - abs(paid[index]))
                    cap = min(volume*cfg.minute_fraction, budget/px)
                    if buy:
                        cap = min(cap, max(0., book.cash)/px)
                    # Permit odd lots only for a complete exit.
                    if not buy and rem == book.shares[j] and rem <= cap:
                        size = rem
                    else:
                        size = (int(min(cap,rem))//lot)*lot
                    while size > 0:
                        traded = size if buy else -size
                        value = px*traded
                        fee = book.multiplier * cost(value, adv, day.tax, cfg)
                        if value+fee <= book.cash+1.e-8:
                            break
                        size = size-lot if buy else 0
                    if size > 0:
                        if not buy and size > book.shares[j]:
                            raise ArithmeticError("Unsettled sale")
                        book.cash -= value+fee
                        book.shares[j] += traded
                        if book.cash < -1.e-6:
                            raise ArithmeticError("Used future cash")
                        qty[index] += traded
                        paid[index] += value
                        fees[index] += fee
                        completed[int(buy)] += size*mark
                        peak = max(peak,size/volume)
                        count += 1
                        if record:
                            book.children.append((day.date,int(j),minute,q,traded,value,fee))
                if qty[index] != q:
                    later.append((index,j,q,mark,lot,adv))
            active = later
        buys = sells = partial = blocked_buy = blocked_sell = 0
        for z,(j,q) in enumerate(parents):
            if not qty[z]:
                blocked_buy += int(q>0)
                blocked_sell += int(q<0)
                continue
            if ((q > 0) != (qty[z] > 0) or abs(qty[z]) > abs(q) or
                    abs(paid[z]) > cfg.adv_fraction*day.adv[j]+1.e-5):
                raise ArithmeticError("Parent order exceeded")
            partial += int(qty[z] != q)
            buys += int(q>0)
            sells += int(q<0)
            if record:
                book.trades.append((day.date,int(j),q,qty[z],paid[z],fees[z]))
        if peak > cfg.minute_fraction+1.e-12:
            raise ArithmeticError("Participation breached")
        return dict(turnover=sum(map(abs,paid))/book.previous, fee=sum(fees), buys=buys, sells=sells,
                    blocked_buy=blocked_buy, blocked_sell=blocked_sell, partial=partial,
                    requests=n, children=count, sell_goal=demand[0], buy_goal=demand[1],
                    sell_done=completed[0], buy_done=completed[1], peak_participation=peak)
