from __future__ import annotations

import unittest

import numpy as np

from quantlab.providers.sina import _normalize_etf_events, attach_total_return_pct


def _bar(day: str, close: float) -> dict:
    return {
        "date": day,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": 1.0,
        "amount": close,
        "turnover_rate": None,
    }


class SinaAdjustmentTests(unittest.TestCase):
    def test_duplicate_split_factor_uses_ex_date(self) -> None:
        events = [
            {"date": "2020-01-02", "share_factor": 1.0, "cum_dividend": 0.0},
            {"date": "2022-08-26", "share_factor": 0.5, "cum_dividend": 0.0},
            {"date": "2022-08-29", "share_factor": 0.5, "cum_dividend": 0.0},
            {"date": "2024-05-17", "share_factor": 0.5, "cum_dividend": 0.087},
        ]
        normalized = _normalize_etf_events(events)
        self.assertEqual(
            [e["date"] for e in normalized],
            ["2020-01-02", "2022-08-29", "2024-05-17"],
        )
        # Dividend-only rows keep their own dates.
        self.assertEqual(normalized[-1]["date"], "2024-05-17")

    def test_etf_split_and_cash_dividend_events(self) -> None:
        bars = [_bar("2024-01-02", 10.0), _bar("2024-01-03", 5.2), _bar("2024-01-04", 5.0)]
        events = [
            {"date": "1900-01-01", "share_factor": 1.0, "cum_dividend": 0.0},
            {"date": "2024-01-03", "share_factor": 2.0, "cum_dividend": 0.0},
            {"date": "2024-01-04", "share_factor": 2.0, "cum_dividend": 0.3},
        ]
        out = attach_total_return_pct(bars, "etf", events)
        # TR index: 10 -> 5.2*2=10.4 -> 5.0*2+0.3=10.3
        self.assertTrue(out[0]["pct_chg"] is None)
        self.assertAlmostEqual(out[1]["pct_chg"], 4.0)
        self.assertAlmostEqual(out[2]["pct_chg"], -0.96153846, places=5)

    def test_stock_multiplicative_qfq_factor(self) -> None:
        bars = [_bar("2024-01-02", 100.0), _bar("2024-01-03", 90.0), _bar("2024-01-04", 99.0)]
        events = [("2024-01-02", 1.25), ("2024-01-04", 1.0)]
        out = attach_total_return_pct(bars, "stock", events)
        # TR index: 100/1.25=80 -> 90/1.25=72 (-10%) -> 99/1.0=99 (+37.5%)
        self.assertTrue(out[0]["pct_chg"] is None)
        self.assertAlmostEqual(out[1]["pct_chg"], -10.0)
        self.assertAlmostEqual(out[2]["pct_chg"], 37.5)

    def test_etf_dividend_is_reinvested_in_chain_return(self) -> None:
        bars = [_bar("2024-01-02", 100.0), _bar("2024-01-03", 95.0), _bar("2024-01-04", 104.5)]
        events = [
            {"date": "1900-01-01", "share_factor": 1.0, "cum_dividend": 0.0},
            {"date": "2024-01-03", "share_factor": 1.0, "cum_dividend": 5.0},
        ]
        out = attach_total_return_pct(bars, "etf", events)
        # Day 1: (95+5)/100 - 1 = 0%; Day 2: 104.5/95 - 1 = +10% (not 109.5/100).
        self.assertAlmostEqual(out[1]["pct_chg"], 0.0)
        self.assertAlmostEqual(out[2]["pct_chg"], 10.0)


if __name__ == "__main__":
    unittest.main()
