from __future__ import annotations

import unittest
from datetime import datetime

import pandas as pd

from quantlab.reference import (
    _fit_label,
    _next_threshold,
    _trigger_return,
    analyze_rebalances,
)


def _ts(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timestamp() * 1000.0


class ReferenceHelperTests(unittest.TestCase):
    def test_fit_label(self) -> None:
        self.assertEqual(_fit_label(True, True), "高增长高质量")
        self.assertEqual(_fit_label(True, False), "高增长·质量待验证")
        self.assertEqual(_fit_label(False, True), "高质量·增长待验证")
        self.assertEqual(_fit_label(False, False), "双项待验证")
        self.assertEqual(_fit_label(None, True), "数据待验证")

    def test_weight_threshold_triggers(self) -> None:
        self.assertEqual(_next_threshold(8.0, [10, 15, 20]), 10.0)
        self.assertIsNone(_next_threshold(25.0, [10, 15, 20]))
        # From 10% to 15%, ceteris paribus: r = (0.15-0.10)/(0.10*0.85).
        self.assertAlmostEqual(_trigger_return(10.0, 15.0), 0.05 / 0.085)
        self.assertIsNone(_trigger_return(15.0, 10.0))


class RebalanceAnalysisTests(unittest.TestCase):
    def test_initial_build_excluded_and_add_forward_returns(self) -> None:
        dates = pd.bdate_range("2024-08-01", periods=160)
        closes = pd.Series([10.0 + 0.05 * i for i in range(160)], index=dates)
        prices = pd.DataFrame(
            {
                "symbol": "000001",
                "date": [d.strftime("%Y-%m-%d") for d in dates],
                "close_adj": closes.values,
                "close_raw": closes.values,
                "amount": 1_000_000.0,
            }
        )
        benchmark = pd.Series([100.0 + 0.05 * i for i in range(160)], index=dates)
        events = [
            {
                "id": 1, "category": "user_rebalancing", "status": "success",
                "prev_bebalancing_id": None, "created_at": _ts("2025-01-02 09:30:00"),
                "updated_at": _ts("2025-01-02 09:30:00"),
                "rebalancing_histories": [
                    {"stock_symbol": "SZ000001", "stock_name": "测试", "prev_weight": None, "target_weight": 5.0}
                ],
            },
            {
                "id": 2, "category": "user_rebalancing", "status": "success",
                "prev_bebalancing_id": 1, "created_at": _ts("2025-01-10 09:35:00"),
                "updated_at": _ts("2025-01-10 09:35:00"),
                "rebalancing_histories": [
                    {"stock_symbol": "SZ000001", "stock_name": "测试", "prev_weight_adjusted": 5.0, "target_weight": 8.0}
                ],
            },
            {
                "id": 3, "category": "sys_rebalancing", "status": "success",
                "prev_bebalancing_id": 2, "created_at": _ts("2025-01-15 09:30:00"),
                "updated_at": _ts("2025-01-15 09:30:00"),
                "rebalancing_histories": [
                    {"stock_symbol": "SZ000001", "stock_name": "测试", "prev_weight_adjusted": 8.0, "target_weight": 8.0}
                ],
            },
        ]
        result = analyze_rebalances("TEST", events, prices, benchmark, as_of="2025-02-28")
        self.assertEqual(result["events_total"], 3)
        self.assertEqual(result["user_success_events"], 2)
        self.assertEqual(result["sys_events"], 1)
        self.assertEqual(result["aggregate_trades"], 2)
        self.assertEqual(result["meaningful_trades"], 1)
        self.assertEqual(result["adds"], 1)
        self.assertEqual(result["trims"], 0)
        row = result["trade_rows"][0]
        self.assertEqual(row["symbol"], "000001")
        self.assertEqual(row["delta_pp"], 3.0)
        self.assertIn("fwd_20", row)
        self.assertGreater(row["prior20"], 0)
        self.assertGreater(row["fwd_20"], 0)
        self.assertEqual(result["forward"]["20"]["add"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
