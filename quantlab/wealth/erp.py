"""ERP / stock-bond spread bridge utilities.

These functions do arithmetic on supplied inputs only.  They do **not** claim
that ``earnings_yield - risk_free`` is a clean equity risk premium, nor that
its residual is an "institutional risk premium".  The stock-bond spread is a
useful proxy whose change must be decomposed into its observable pieces first
(earnings, price, risk-free rate, composition) before any institutional
interpretation is attempted.

All rates are decimals (0.0533 = 5.33%).  Multiply outputs by 100 for
percentage points.  ``spread_bridge`` and ``ey_bridge`` are exact arithmetic
bridges for aggregate totals; index composition changes still need a separate
stock-level attribution.
"""

from __future__ import annotations

import math


def stock_bond_spread(earnings_yield: float, risk_free: float) -> float:
    """Earnings yield minus the risk-free rate (a proxy, not pure ERP)."""
    return float(earnings_yield) - float(risk_free)


def spread_bridge(ey0: float, rf0: float, ey1: float, rf1: float) -> dict:
    """Bridge the change in ``EY - rf``: ΔEY contributes +, Δrf contributes -.

    ``delta_spread = delta_ey - delta_rf``.  ``bridge_residual`` should be
    numerically zero; a non-zero value means the supplied rounded inputs do
    not add up exactly.
    """
    ey0, rf0, ey1, rf1 = map(float, (ey0, rf0, ey1, rf1))
    delta_ey = ey1 - ey0
    delta_rf = rf1 - rf0
    delta_spread = stock_bond_spread(ey1, rf1) - stock_bond_spread(ey0, rf0)
    return {
        "ey0": ey0,
        "rf0": rf0,
        "ey1": ey1,
        "rf1": rf1,
        "delta_ey": delta_ey,
        "delta_rf": delta_rf,
        "delta_spread": delta_spread,
        "ey_contribution": delta_ey,
        "rf_contribution": -delta_rf,
        "bridge_residual": delta_spread - (delta_ey - delta_rf),
    }


def ey_bridge(price0: float, earnings0: float, price1: float, earnings1: float) -> dict:
    """Exact bridge of aggregate E/P into price and earnings effects.

    ``E1/P1 - E0/P0 = (E1-E0)/P1 + E0*(1/P1-1/P0)``.

    The first term is the earnings effect at the new price; the second is the
    price effect at the old earnings.  This is an aggregate identity; it does
    not strip out index composition changes or accounting revisions.
    """
    p0, e0, p1, e1 = map(float, (price0, earnings0, price1, earnings1))
    if p0 <= 0 or p1 <= 0:
        raise ValueError("prices must be positive")
    ey0 = e0 / p0
    ey1 = e1 / p1
    earnings_effect = (e1 - e0) / p1
    price_effect = e0 * (1.0 / p1 - 1.0 / p0)
    total = ey1 - ey0
    return {
        "ey0": ey0,
        "ey1": ey1,
        "delta_ey": total,
        "earnings_effect": earnings_effect,
        "price_effect": price_effect,
        "bridge_residual": total - (earnings_effect + price_effect),
    }


def realized_erp(total_return: float, risk_free_return: float) -> float:
    """Realized equity excess return: total return minus the matched risk-free return."""
    return float(total_return) - float(risk_free_return)


def compound_return(returns) -> float:
    """Compound a sequence of simple returns."""
    out = 1.0
    for r in returns:
        out *= 1.0 + float(r)
    return out - 1.0


def annualize_volatility(returns, periods_per_year: int = 252) -> float:
    """Simple sample standard deviation of returns, annualized."""
    vals = [float(r) for r in returns]
    if len(vals) < 2:
        return float("nan")
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
    return math.sqrt(var) * math.sqrt(periods_per_year)
