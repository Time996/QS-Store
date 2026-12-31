"""Equity-supply / "four forces" balance metrics.

Supply-side factors (IPO, share reductions, refinancing/seasoned offerings,
unlocks, short-selling/reverse mechanisms) can offset long-term capital inflows.
This module only does arithmetic on supplied flows; "not yet large-scale" is a
policy state to be measured, not a permanent support assumption.
"""

from __future__ import annotations


def net_equity_supply(ipo_proceeds: float, refinancing_proceeds: float,
                      net_reductions: float, buybacks: float) -> float:
    """Net equity supply in CNY: IPO + refinancing + net reductions - buybacks.

    Dividends are a cash return to investors but are not share supply; keep them
    in the G-layer net-cash-return metric.  Gross vs net reductions must be
    labelled explicitly by the caller.
    """
    return float(ipo_proceeds) + float(refinancing_proceeds) + float(net_reductions) - float(buybacks)


def net_supply_ratio(net_supply: float, free_float_mcap: float) -> float:
    """Net supply divided by A-share free-float market cap."""
    if float(free_float_mcap) <= 0:
        raise ValueError("free_float_mcap must be positive")
    return float(net_supply) / float(free_float_mcap)


def unlock_overhang(upcoming_unlocks: float, free_float_mcap: float) -> float:
    """Potential supply from upcoming share unlocks / free-float market cap."""
    if float(free_float_mcap) <= 0:
        raise ValueError("free_float_mcap must be positive")
    return float(upcoming_unlocks) / float(free_float_mcap)


def short_balance_ratio(short_balance: float, free_float_mcap: float) -> float:
    """Short-selling / securities-lending balance / free-float market cap."""
    if float(free_float_mcap) <= 0:
        raise ValueError("free_float_mcap must be positive")
    return float(short_balance) / float(free_float_mcap)
