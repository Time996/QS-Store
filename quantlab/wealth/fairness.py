"""Microstructure / trading-infrastructure fairness metrics.

These are measurement primitives for evaluating execution quality and market
fairness once order/message/quote/route data exist.  They do not by themselves
identify "unfair" trading: effective spread and price impact are liquidity
costs, latency is a route/participant characteristic, and market making vs
latency arbitrage vs illegal manipulation must be separated.

All inputs are supplied by the caller; no A-share message/latency data is
embedded.  The F-layer data contracts live in ``quantlab.wealth.contracts``.
"""

from __future__ import annotations

import numpy as np


def quoted_spread_bps(bid: float, ask: float) -> float:
    """Quoted spread in basis points: (ask - bid) / mid * 10000."""
    bid, ask = float(bid), float(ask)
    if bid <= 0 or ask <= bid:
        raise ValueError("require 0 < bid < ask")
    mid = (bid + ask) / 2.0
    return (ask - bid) / mid * 10000.0


def effective_spread_bps(trade_price: float, mid_price: float) -> float:
    """Effective spread in bps: 2 * |trade - mid| / mid * 10000."""
    trade_price, mid_price = float(trade_price), float(mid_price)
    if mid_price <= 0:
        raise ValueError("mid_price must be positive")
    return 2.0 * abs(trade_price - mid_price) / mid_price * 10000.0


def price_impact_bps(mid_before: float, mid_after: float) -> float:
    """Signed mid-price move in bps around an execution (direction depends on side)."""
    mid_before, mid_after = float(mid_before), float(mid_after)
    if mid_before <= 0:
        raise ValueError("mid_before must be positive")
    return (mid_after - mid_before) / mid_before * 10000.0


def cancel_to_trade_ratio(cancels: float, trades: float) -> float:
    """Cancel attempts per executed trade; requires positive trades."""
    if float(trades) <= 0:
        raise ValueError("trades must be positive")
    return float(cancels) / float(trades)


def order_to_trade_ratio(orders: float, trades: float) -> float:
    """Order attempts per executed trade; requires positive trades."""
    if float(trades) <= 0:
        raise ValueError("trades must be positive")
    return float(orders) / float(trades)


def fill_rate(filled: float, submitted: float) -> float:
    """Filled quantity / submitted quantity."""
    filled, submitted = float(filled), float(submitted)
    if submitted <= 0 or filled < 0:
        raise ValueError("require submitted > 0 and filled >= 0")
    return filled / submitted


def latency_percentiles(latencies_ms) -> dict:
    """Summary of end-to-end latency observations in milliseconds."""
    vals = np.asarray([float(x) for x in latencies_ms if x is not None and np.isfinite(float(x))], dtype=float)
    if len(vals) == 0:
        return {"n": 0, "p50": float("nan"), "p90": float("nan"), "p99": float("nan"), "max": float("nan")}
    return {
        "n": int(len(vals)),
        "p50": float(np.quantile(vals, 0.50)),
        "p90": float(np.quantile(vals, 0.90)),
        "p99": float(np.quantile(vals, 0.99)),
        "max": float(vals.max()),
    }


def latency_gap_ms(fast_ms, slow_ms) -> dict:
    """Differences in latency percentiles between two participant/route groups."""
    if len(fast_ms) == 0 or len(slow_ms) == 0:
        raise ValueError("both groups must be non-empty")
    a = latency_percentiles(fast_ms)
    b = latency_percentiles(slow_ms)
    return {
        "p50_gap": b["p50"] - a["p50"],
        "p90_gap": b["p90"] - a["p90"],
        "p99_gap": b["p99"] - a["p99"],
    }
