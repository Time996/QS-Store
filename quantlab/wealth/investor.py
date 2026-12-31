"""Investor-experience measures: money-weighted and time-weighted returns.

Manager performance is usually assessed with time-weighted returns (TWR), while
the experience of a real investor who adds and withdraws money is captured by
money-weighted returns (MWR / IRR; see the GIPS distinction between TWR and
MWR).  The difference is a behavior-gap proxy, not a stock factor.

These functions operate on supplied data.  No account or fund-flow data is
embedded here; the data contracts are in ``quantlab.wealth.contracts``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def money_weighted_return(cashflows) -> float:
    """Annualized MWR (XIRR) for dated cashflows.

    ``cashflows`` is an iterable of ``(date, amount)``; contributions are
    negative and withdrawals / terminal value are positive.  Returns are
    annualized using actual/365.  A unique sign change is required; the solver
    is a bracketed bisection so it does not depend on a starting guess.
    """
    flows = []
    for d, a in cashflows:
        ts = pd.Timestamp(d)
        if pd.isna(ts):
            raise ValueError("cashflow date is missing")
        flows.append((ts, float(a)))
    flows.sort(key=lambda x: x[0])
    if not flows:
        raise ValueError("cashflows are empty")
    if not any(a < 0 for _, a in flows) or not any(a > 0 for _, a in flows):
        raise ValueError("cashflows must contain both contributions and withdrawals")
    origin = flows[0][0]
    dates = [(ts - origin).days / 365.0 for ts, _ in flows]
    amounts = [a for _, a in flows]

    def npv(rate: float) -> float:
        return float(sum(a / (1.0 + rate) ** t for a, t in zip(amounts, dates)))

    lo, hi = -0.999999, 10.0
    f_lo, f_hi = npv(lo), npv(hi)
    # Expand the upper bracket for extreme positive returns.
    tries = 0
    while f_lo * f_hi > 0 and tries < 40:
        hi = hi * 2.0
        f_hi = npv(hi)
        tries += 1
    if f_lo * f_hi > 0:
        raise ValueError("could not bracket a money-weighted return")
    for _ in range(200):
        mid = (lo + hi) / 2.0
        f_mid = npv(mid)
        if abs(f_mid) < 1e-10:
            return float(mid)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo = mid
            f_lo = f_mid
    return float((lo + hi) / 2.0)


def time_weighted_return(period_returns) -> float:
    """Compound a sequence of sub-period simple returns into a TWR."""
    out = 1.0
    for r in period_returns:
        out *= 1.0 + float(r)
    return out - 1.0


def behavior_gap(money_weighted: float, time_weighted: float) -> float:
    """MWR minus TWR; negative means the investor's cash-flow timing hurt."""
    return float(money_weighted) - float(time_weighted)


def return_distribution(returns) -> dict:
    """Summary of an investor/account return distribution."""
    vals = np.asarray([float(x) for x in returns if x is not None and np.isfinite(float(x))], dtype=float)
    if len(vals) == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "profit_ratio": float("nan"),
                "p10": float("nan"), "p90": float("nan")}
    return {
        "n": int(len(vals)),
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "profit_ratio": float((vals > 0).mean()),
        "p10": float(np.quantile(vals, 0.10)),
        "p90": float(np.quantile(vals, 0.90)),
    }
