"""Institutional-discount proxies and institutional-risk evidence helpers.

An A-H premium is a useful but **composite** proxy: the same firm trades in two
markets with different investor bases, currencies, capital controls, liquidity,
dividend taxes and index membership.  It must not be labelled as a pure
"institutional risk premium".  The scorecard / identification design lives in
``docs/制度性风险溢价与股债利差.md``; this module only provides arithmetic and
data contracts.
"""

from __future__ import annotations


def a_h_premium(a_price_cny: float, h_price_hkd: float, cny_per_hkd: float) -> float:
    """A-share premium over the H-share, both expressed in CNY.

    ``cny_per_hkd`` is CNY per 1 HKD (e.g. 0.90).  The result is
    ``a_price_cny / (h_price_hkd * cny_per_hkd) - 1``.
    """
    a, h, fx = float(a_price_cny), float(h_price_hkd), float(cny_per_hkd)
    if a <= 0 or h <= 0 or fx <= 0:
        raise ValueError("prices and fx must be positive")
    return a / (h * fx) - 1.0


def event_abnormal_spread(asset_return: float, benchmark_return: float) -> float:
    """Simple event-window abnormal return; market-model adjustment is a later step."""
    return float(asset_return) - float(benchmark_return)
