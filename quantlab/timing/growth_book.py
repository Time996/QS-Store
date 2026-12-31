"""One 10:00 instruction, settled inventory and dated child-order charges."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..brokerage import STANDARD, charges, effective, rates
from .dual_clock import AM, DualBook
from .execution import LOT, adjust, execute, order


class GrowthBook(DualBook):
    """The morning-only subset of DualBook with an independently checked fee breakdown."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not len(self.index) or not self.index.is_unique or not self.index.is_monotonic_increasing:
            raise ValueError("Need ordered, unique trading dates")
        self.tariffs = [effective(self.cfg, day) for day in self.index]
        for day, row in zip(self.index, self.schedule, strict=True):
            if rates(day)[1] != row[6]:
                raise ValueError("Disagreement on dated stamp duty")

    def replay(self, target, *, legacy=False, multiplier=1.):
        if not math.isfinite(multiplier) or multiplier < 0:
            raise ValueError("Invalid fee multiplier")
        if isinstance(target, pd.Series):
            if not target.index.is_unique or not self.index.isin(target.index).all():
                raise ValueError("Missing or duplicate instructions")
            values = target.reindex(self.index).to_numpy(dtype=float)
        else:
            values = np.broadcast_to(target, len(self.index))
        if ((values < 0) | (values > 1)).any():
            raise ValueError("Long-only unlevered weights required")
        g = self.grid
        prev = cash = self.cfg.capital
        shares, rows = 0, []
        for pos, (day, slot, weight) in enumerate(zip(self.index, self.schedule, values, strict=True)):
            i = pos + self.offset
            ratio, ref, mark, adv, st, limit, tax, tradable, _ = slot
            cfg = self.cfg if legacy else self.tariffs[pos]
            shares, cash = adjust(shares, cash, ref, ratio)
            initial = sellable = shares
            now = g.price[i, AM]
            qty = order(shares, cash, now, 0 if st else weight, cfg.band) if tradable else 0
            pending, fills, minima = qty, 0, 0
            turnover = fees = commission = stamp = transfer = slip = impact = 0.
            for t in range(AM + self.delay, AM + self.delay + self.minutes):
                if not pending:
                    break
                px = g.price[i, t]
                if not (np.isfinite(px) and px > 0 and np.isfinite(adv)):
                    continue
                cap = max(0., cfg.adv_fraction * adv - turnover) / px
                request = pending if abs(pending) <= cap else int(np.sign(pending)) * int(cap // LOT) * LOT
                delta, fee, _ = execute(request, sellable, cash, px, g.quantity[i, t], g.flag[i, t],
                                        ref, adv, limit, tax, multiplier, cfg)
                if not delta:
                    continue
                value = delta * px
                if not legacy:
                    part = charges(value, adv, day, self.cfg)
                    if not math.isclose(part.total * multiplier, fee, abs_tol=1e-8, rel_tol=1e-12):
                        raise ArithmeticError("Child fee does not reconcile")
                    commission += part.commission * multiplier
                    transfer += part.transfer * multiplier
                    stamp += part.stamp * multiplier
                    slip += part.slippage * multiplier
                    impact += part.impact * multiplier
                    minima += int(part.commission == STANDARD.minimum)
                cash -= value + fee
                fees += fee
                turnover += abs(value)
                sellable += min(delta, 0)
                shares += delta
                pending -= delta
                fills += 1
                if min(cash, shares, sellable) < -1e-7 or sellable > shares or turnover > cfg.adv_fraction * adv + 1e-7:
                    raise ArithmeticError("Cash, settlement or daily liquidity breach")
            if shares and not mark > 0:
                raise ArithmeticError("Missing closing mark")
            nav = cash + (shares * mark if shares else 0.)
            if not nav > 0 or initial + qty - pending != shares:
                raise ArithmeticError("Unreconciled inventory or account")
            rows.append((nav / self.cfg.capital, nav / prev - 1, 1 - cash / nav, turnover / prev, fees, fills,
                         initial, shares, sellable, cash, qty, qty - pending, minima, commission, transfer, stamp,
                         slip, impact))
            prev = nav
        cols = ("nav ret exposure turnover fee fills initial shares sellable cash am_order am_fill minima "
                "commission transfer stamp slippage impact")
        path = pd.DataFrame(rows, index=self.index, columns=cols.split())
        if legacy:
            path = path.iloc[:, :12]
        return path


def parity(book, frozen, targets):
    """Require exact agreement with all saved morning tickets and the close-to-close account."""
    checks = []
    for name, weight in targets.items():
        saved = frozen.loc[frozen.model.eq(name)]
        if not book.index.equals(saved.index) or saved.pm_order.ne(0).any():
            raise ValueError("Frozen calendar or decision clock changed")
        repeated = book.replay(weight, legacy=True)
        for col in repeated:
            if not np.array_equal(saved[col].to_numpy(), repeated[col].to_numpy()):
                raise ValueError(f"Frozen ledger differs for {name}/{col}")
        checks.append(dict(model=name, days=len(saved), fills=int(saved.fills.sum()),
                           net=saved.nav.iloc[-1] - 1, max_abs_return_error=(saved.ret - repeated.ret).abs().max()))
    return pd.DataFrame(checks)
