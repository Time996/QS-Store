"""Explicit Shanghai and Shenzhen ordinary-share costs. All rates below use basis points."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import date, datetime
import math

import pandas as pd

from .timing.execution import Assumptions

TRANSFER_CUT = date(2022, 4, 29)
STAMP_CUT = date(2023, 8, 28)


def trading_day(day):
    if day is None or day is pd.NaT:
        raise ValueError("Missing fee date")
    if isinstance(day, date) and not isinstance(day, datetime):
        d = day
    else:
        value = pd.Timestamp(day)
        if pd.isna(value):
            raise ValueError("Missing fee date")
        if value.tzinfo is not None:
            value = value.tz_convert("Asia/Shanghai")
        d = value.date()
    if d < date(2016, 1, 1):
        raise ValueError("Unsupported historical transfer fee schedule")
    return d


@dataclass(frozen=True)
class Tariff:
    """Gross commission includes exchange handling and regulatory charges. No repeated deduction."""
    commission_bp: float = 1.5
    minimum: float = 5.

    def __post_init__(self):
        if not (math.isfinite(self.commission_bp) and 0 < self.commission_bp <= 30.
                and math.isfinite(self.minimum) and self.minimum >= 0.):
            raise ValueError("Invalid gross commission schedule")


STANDARD = Tariff()


@dataclass(frozen=True)
class Charges:
    commission: float
    transfer: float
    stamp: float
    slippage: float
    impact: float

    @property
    def total(self):
        return self.commission + self.transfer + self.stamp + self.slippage + self.impact


def rates(day):
    d = trading_day(day)
    return (.1 if d >= TRANSFER_CUT else .2, 5. if d >= STAMP_CUT else 10.)


def effective(cfg: Assumptions, day, tariff=STANDARD):
    """Feed the original cash ledger an all-in linear rate. Supply the original cfg each day.

    The ledger already charges stamp duty separately on sales. It has one linear
    two-sided field. Fold transfer into it exactly once for matching only.
    """
    transfer, _ = rates(day)
    return replace(cfg, commission_bp=tariff.commission_bp, minimum=tariff.minimum,
                   slippage_bp=cfg.slippage_bp + transfer)


def charges(value, adv, day, cfg: Assumptions, tariff=STANDARD):
    """Independent breakdown per executed child order. Buys have positive signed value."""
    if not math.isfinite(value):
        raise ValueError("Nonfinite ticket")
    if value == 0:
        return Charges(0., 0., 0., 0., 0.)
    if not (math.isfinite(adv) and adv > 0):
        raise ValueError("Unusable liquidity estimate")
    transfer, tax = rates(day)
    amount = abs(value)
    unit = amount / 10000.
    return Charges(max(tariff.minimum, unit * tariff.commission_bp), unit * transfer,
                   unit * tax if value < 0 else 0., unit * cfg.slippage_bp,
                   unit * cfg.impact_bp * math.sqrt(amount/adv))


class Audit:
    """Reconcile the ledger's aggregate charges against independently priced fills."""

    def __init__(self, cfg: Assumptions, tariff=STANDARD, multiplier=1.):
        if not math.isfinite(multiplier) or multiplier < 0:
            raise ValueError("Invalid cost sensitivity")
        self.base, self.tariff, self.multiplier = cfg, tariff, multiplier
        self.floor_hits = self.tickets = 0
        self.floor_cost = self.turnover = self.charged = 0.
        self.components = dict.fromkeys(Charges.__dataclass_fields__, 0.)

    def terms(self, day):
        return effective(self.base, day, self.tariff)

    def fill(self, value, adv, day, fee):
        due = charges(value, adv, day, self.base, self.tariff)
        if not math.isfinite(fee) or abs(self.multiplier * due.total - fee) > 1.e-6:
            raise ArithmeticError("Unreconciled execution costs")
        if not value:
            return
        self.charged += fee
        self.tickets += 1
        self.turnover += abs(value)
        difference = self.tariff.minimum - abs(value) * self.tariff.commission_bp / 10000.
        if difference > 0:
            self.floor_hits += 1
            self.floor_cost += difference * self.multiplier
        for field, amount in vars(due).items():
            self.components[field] += amount * self.multiplier

    def totals(self):
        if not math.isclose(self.charged, sum(self.components.values()), abs_tol=1.e-4, rel_tol=1.e-10):
            raise ArithmeticError("Unreconciled running costs")
        return dict(**self.components, fees=self.charged, floor_hits=self.floor_hits,
                    floor_cost=self.floor_cost, notional=self.turnover,
                    paid_bp=1.e4*self.charged/self.turnover if self.turnover else 0.)


def round_trip(amount, adv, day, tickets=1, *, cfg=Assumptions(), tariff=STANDARD):
    """Equal buy and sell notional at one fee schedule, with equal independent orders per leg."""
    if not math.isfinite(amount) or amount <= 0 or type(tickets) is not int or tickets < 1:
        raise ValueError("Expected positive amount and number of tickets")
    rows = []
    for sign, side in ((1, "buy"), (-1, "sell")):
        part = charges(sign * amount / tickets, adv, day, cfg, tariff)
        exchange = (part.commission + part.transfer + part.stamp) * tickets
        rows.append(dict(side=side, **{k: v * tickets for k, v in vars(part).items()},
                         explicit=exchange, total=part.total * tickets))
    frame = pd.DataFrame(rows).set_index("side")
    frame.loc["both"] = frame.sum()
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate ordinary-share fees in yuan, using one rate date.")
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--amount", type=float, required=True, help="Executed yuan per side")
    parser.add_argument("--adv", type=float, required=True, help="Past average daily yuan turnover")
    parser.add_argument("--tickets", type=int, default=1, help="Separate equal orders per side")
    args = parser.parse_args()
    print(round_trip(args.amount, args.adv, args.date, args.tickets).round(2).to_string())
