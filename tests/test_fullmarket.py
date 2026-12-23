from __future__ import annotations

import math
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from quantlab.fullmarket import (
    _fm_tags_flags,
    history_factor_snapshot,
    neutral_rank_score,
)
from quantlab.providers.fullmarket import (
    classify_etf,
    is_st_name,
    latest_report_period,
)


class ReportPeriodTests(unittest.TestCase):
    def test_latest_period_respects_statutory_deadlines(self) -> None:
        self.assertEqual(latest_report_period("2026-12-21"), "2026-09-30")
        self.assertEqual(latest_report_period("2026-09-15"), "2026-06-30")
        self.assertEqual(latest_report_period("2026-05-01"), "2026-03-31")
        self.assertEqual(latest_report_period("2027-01-15"), "2026-09-30")


class EtfClassificationTests(unittest.TestCase):
    RULES = [
        {"category": "债券", "keywords": ["债", "短融"]},
        {"category": "商品", "keywords": ["黄金ETF", "豆粕", "期货", "有色ETF大成"]},
        {"category": "海外", "keywords": ["恒生", "纳指", "港股"]},
    ]

    def test_equity_etfs_are_kept(self) -> None:
        self.assertEqual(classify_etf("沪深300ETF华泰柏瑞", self.RULES)[0], "a_equity")
        self.assertEqual(classify_etf("红利低波50ETF南方", self.RULES)[0], "a_equity")
        self.assertEqual(classify_etf("黄金股ETF华夏", self.RULES)[0], "a_equity")
        self.assertEqual(classify_etf("有色金属ETF南方", self.RULES)[0], "a_equity")

    def test_non_equity_etfs_are_excluded(self) -> None:
        self.assertEqual(classify_etf("黄金ETF博时", self.RULES)[0], "excluded_商品")
        self.assertEqual(classify_etf("恒生科技ETF", self.RULES)[0], "excluded_海外")
        self.assertEqual(classify_etf("5年地方债ETF", self.RULES)[0], "excluded_债券")
        self.assertEqual(classify_etf("有色ETF大成", self.RULES)[0], "excluded_商品")

    def test_st_name_detection(self) -> None:
        self.assertTrue(is_st_name("*ST易购"))
        self.assertTrue(is_st_name("ST中安"))
        self.assertTrue(is_st_name("XX退"))
        self.assertFalse(is_st_name("贵州茅台"))

    def test_real_config_etf_classification_regressions(self) -> None:
        cfg = json.loads(
            (Path(__file__).resolve().parents[1] / "config" / "fullmarket.json").read_text(
                encoding="utf-8"
            )
        )
        rules = cfg["etf_exclude"]
        include = cfg.get("etf_include_keywords", [])
        cases = {
            "自由现金流ETF华夏": "a_equity",
            "现金流ETF中银": "a_equity",
            "富时A50ETF汇添富": "a_equity",
            "标普A股红利ETF华宝": "a_equity",
            "红利低波50ETF南方": "a_equity",
            "日本东证指数ETF南方": "excluded_海外",
            "新兴亚洲ETF招商": "excluded_海外",
            "沪港深科技ETF": "excluded_海外",
            "黄金ETF博时": "excluded_商品",
            "5年地方债ETF鹏华": "excluded_债券",
        }
        for name, expected in cases.items():
            self.assertEqual(
                classify_etf(name, rules, include)[0], expected, name
            )


class NeutralScoreTests(unittest.TestCase):
    def test_industry_neutral_rank(self) -> None:
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        groups = pd.Series(["A"] * 5 + ["B"] * 5)
        scores = neutral_rank_score(values, groups, direction=1, min_group=5)
        # Best in each industry gets 100 regardless of absolute level.
        self.assertAlmostEqual(scores.iloc[4], 100.0)
        self.assertAlmostEqual(scores.iloc[9], 100.0)
        self.assertAlmostEqual(scores.iloc[0], 0.0)
        self.assertAlmostEqual(scores.iloc[2], 50.0)

    def test_negative_valuation_gets_zero_and_missing_stays_nan(self) -> None:
        values = pd.Series([-5.0, 5.0, 10.0, 20.0, 40.0, np.nan])
        groups = pd.Series(["A"] * 6)
        scores = neutral_rank_score(values, groups, direction=-1, min_group=5)
        self.assertAlmostEqual(scores.iloc[0], 0.0)
        self.assertAlmostEqual(scores.iloc[1], 100.0)
        self.assertTrue(math.isnan(scores.iloc[5]))


class HistoryFactorTests(unittest.TestCase):
    def test_history_factor_snapshot_on_trending_series(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=260)
        close = pd.Series(10.0 + 0.02 * np.arange(len(dates)) + 0.05 * np.sin(np.arange(len(dates)) / 5.0))
        frame = pd.DataFrame(
            {
                "date": [d.strftime("%Y-%m-%d") for d in dates],
                "close_adj": close,
                "volume": 1_000_000.0,
                "amount": close * 1_000_000.0,
            }
        )
        result = history_factor_snapshot(frame)
        self.assertGreater(result["ret_20"], 0.0)
        self.assertGreater(result["ret_60"], 0.0)
        self.assertGreater(result["ma200_gap"], 0.0)
        self.assertGreaterEqual(result["max_drawdown_120"], 0.0)
        self.assertEqual(result["last_date"], dates[-1].strftime("%Y-%m-%d"))
        self.assertEqual(result["bars"], 260)
        self.assertAlmostEqual(result["volume_ratio_5_60"], 1.0)

    def test_tags_and_flags(self) -> None:
        dims = {"quality": 80.0, "valuation": 20.0, "trend": 75.0, "flow": 65.0, "risk": 25.0}
        raw = {"net_profit_yoy": -10.0, "pe_ttm": 15.0}
        tags, flags = _fm_tags_flags("stock", 71.0, dims, raw)
        self.assertIn("全市场优选", tags)
        self.assertIn("基本面优", tags)
        self.assertIn("趋势向上", tags)
        self.assertIn("估值偏高", flags)
        self.assertIn("盈利同比下滑", flags)
        self.assertIn("波动偏高", flags)


if __name__ == "__main__":
    unittest.main()
