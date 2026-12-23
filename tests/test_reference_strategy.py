from __future__ import annotations

import unittest

import pandas as pd

from quantlab.reference_strategy import (
    _execute_rebalance,
    _select_top,
    pit_snapshot,
)


class ReferenceStrategyHelperTests(unittest.TestCase):
    def test_pit_snapshot_ignores_future_notice(self) -> None:
        frame = pd.DataFrame(
            [
                {"symbol": "A", "REPORTDATE": "2024-09-30", "NOTICE_DATE": "2024-10-30", "YSTZ": 30.0, "SJLTZ": 40.0, "roe_annualized": 20.0, "XSMLL": 30.0, "ocf_to_profit": 1.0, "high_growth": True, "high_quality": True, "bucket": "gq"},
                {"symbol": "A", "REPORTDATE": "2024-12-31", "NOTICE_DATE": "2025-04-20", "YSTZ": 5.0, "SJLTZ": -10.0, "roe_annualized": 5.0, "XSMLL": 10.0, "ocf_to_profit": 0.1, "high_growth": False, "high_quality": False, "bucket": "neither"},
            ]
        )
        snap_early = pit_snapshot(frame, "2025-02-28")
        self.assertEqual(snap_early.loc["A", "YSTZ"], 30.0)
        snap_late = pit_snapshot(frame, "2025-05-01")
        self.assertEqual(snap_late.loc["A", "YSTZ"], 5.0)

    def test_select_top_by_score_with_industry_cap(self) -> None:
        snapshot = pd.DataFrame(
            {
                "gq_score": [95, 90, 85, 80, 75],
                "growth_score": [90, 85, 80, 75, 70],
                "quality_score": [100, 95, 90, 85, 80],
            },
            index=["A", "B", "C", "D", "E"],
        )
        eligible = {s: True for s in snapshot.index}
        industries = {"A": "电子", "B": "电子", "C": "电子", "D": "电子", "E": "通信"}
        selected = _select_top(snapshot, eligible, industries, top_n=4, max_industry=2)
        # At most two electronics names, then E (通信), then the next eligible would violate? D is third electronics.
        self.assertEqual(selected, ["A", "B", "E"])

    def test_execute_rebalance_charges_cost_and_no_negative_cash(self) -> None:
        prices = pd.Series({"A": 10.0, "B": 20.0})
        shares, cash, trades, turnover = _execute_rebalance(
            shares={},
            cash=1.0,
            prices=prices,
            targets={"A": 0.5, "B": 0.5},
            commission_rate=0.00025,
            slippage_rate=0.0005,
            stamp_rate=0.0005,
        )
        self.assertGreaterEqual(cash, 0.0)
        self.assertAlmostEqual(sum(shares[s] * prices[s] for s in shares) + cash, 1.0 - sum(t["cost"] for t in trades), places=5)
        self.assertGreater(sum(t["cost"] for t in trades), 0.0)
        self.assertAlmostEqual(turnover, 1.0, places=2)
        # Full sell now pays stamp duty as well.
        shares2, cash2, trades2, _ = _execute_rebalance(
            shares=shares,
            cash=cash,
            prices=prices,
            targets={},
            commission_rate=0.00025,
            slippage_rate=0.0005,
            stamp_rate=0.0005,
        )
        self.assertEqual(shares2, {})
        self.assertGreater(cash2, 0.9)
        self.assertTrue(all(t["action"] == "sell" for t in trades2))


if __name__ == "__main__":
    unittest.main()
