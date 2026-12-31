"""Capital-liquidity / patient-capital metrics.

Money liquidity (M2, bank deposits, short funding) is not the same as the
effective supply of long-duration, loss-absorbing equity capital.  This module
implements the arithmetic for the three quantities discussed in the system:

* stock: long-term equity holdings / A-share free-float market cap;
* flow: long-term net buying / annual M2 increment;
* net cash return: (dividends + buybacks - equity issuance) / total market cap.

Balance changes are not net purchases: price appreciation and accounting
revaluation can move balances without any cash entering equities.  All inputs
are supplied by the caller; the G-layer data contracts are in ``contracts.py``.
"""

from __future__ import annotations


def long_term_equity_share(holding: float, free_float_mcap: float) -> float:
    """Long-term equity holding as a share of A-share free-float market cap."""
    if float(free_float_mcap) <= 0:
        raise ValueError("free_float_mcap must be positive")
    return float(holding) / float(free_float_mcap)


def net_buy_to_m2_increment(net_buy: float, m2_increment: float) -> float:
    """Long-term net buying divided by the annual increment of M2."""
    if float(m2_increment) == 0:
        raise ValueError("m2_increment must be non-zero")
    return float(net_buy) / float(m2_increment)


def net_cash_return(dividends: float, buybacks: float, equity_issuance: float, total_market_cap: float) -> float:
    """(cash dividends + buybacks - equity issuance) / total market cap."""
    if float(total_market_cap) <= 0:
        raise ValueError("total_market_cap must be positive")
    return (float(dividends) + float(buybacks) - float(equity_issuance)) / float(total_market_cap)


def implied_net_buy(balance_start: float, balance_end: float, market_return: float) -> float:
    """Infer net buying from a market-value balance after removing price appreciation.

    ``implied_net_buy = balance_end - balance_start * (1 + market_return)``.
    This is a residual and still contains contributions/withdrawals, revaluation,
    scope changes and data revisions; use only with those caveats.
    """
    if float(balance_end) < 0 or float(balance_start) < 0:
        raise ValueError("balances must be non-negative")
    return float(balance_end) - float(balance_start) * (1.0 + float(market_return))
