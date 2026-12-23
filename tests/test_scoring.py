from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quantlab.scoring import (
    build_total_return_close,
    compute_quality_events,
    cross_section_scores,
    daily_from_notice_events,
    rolling_max_drawdown,
)


class QualityFactorTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = [
            ("2023-03-31", "2023-04-28", 4.0, 100.0, 80.0),
            ("2023-06-30", "2023-08-25", 8.0, 220.0, 150.0),
            ("2023-09-30", "2023-10-27", 9.0, 350.0, 260.0),
            ("2023-12-31", "2024-04-20", 16.0, 500.0, 420.0),
            ("2024-03-31", "2024-04-28", 5.0, 130.0, 90.0),
        ]
        self.fund = pd.DataFrame(
            [
                {
                    "symbol": "000001",
                    "report_date": report,
                    "notice_date": notice,
                    "roe_weighted": roe,
                    "net_profit_cum": profit,
                    "ocf_cum": ocf,
                    "profit_yoy": 10.0,
                    "rev_yoy": 8.0,
                    "gross_margin": 30.0,
                }
                for report, notice, roe, profit, ocf in rows
            ]
        )

    def test_ttm_cash_conversion_and_roe_annualization(self) -> None:
        events = compute_quality_events(self.fund).set_index("report_date")
        q4 = events.loc[pd.Timestamp("2023-12-31")]
        self.assertAlmostEqual(q4["roe_annualized"], 16.0)
        self.assertAlmostEqual(q4["ocf_to_profit_ttm"], 420.0 / 500.0)
        q1_2024 = events.loc[pd.Timestamp("2024-03-31")]
        self.assertAlmostEqual(q1_2024["roe_annualized"], 20.0)
        self.assertAlmostEqual(
            q1_2024["ocf_to_profit_ttm"], (90.0 + 420.0 - 80.0) / (130.0 + 500.0 - 100.0)
        )
        q2_2023 = events.loc[pd.Timestamp("2023-06-30")]
        self.assertTrue(np.isnan(q2_2023["ocf_to_profit_ttm"]))

    def test_notice_date_is_strictly_before_trading_date(self) -> None:
        events = compute_quality_events(self.fund)
        dates = pd.DatetimeIndex(
            pd.to_datetime(["2024-04-19", "2024-04-22", "2024-04-26", "2024-04-29"])
        )
        panels = daily_from_notice_events(
            events, dates, ["000001"], ["roe_annualized", "ocf_to_profit_ttm"]
        )
        roe = panels["roe_annualized"]["000001"]
        # 2023 annual report was announced 2024-04-20 (Saturday): first usable 2024-04-22.
        # Before that, only the older 2023Q3 report (ROE=12) is visible.
        self.assertAlmostEqual(roe.loc[pd.Timestamp("2024-04-19")], 12.0)
        self.assertAlmostEqual(roe.loc[pd.Timestamp("2024-04-22")], 16.0)
        self.assertAlmostEqual(roe.loc[pd.Timestamp("2024-04-26")], 16.0)
        # Q1 2024 reported 2024-04-28 (Sunday): usable 2024-04-29, not same-day lookahead.
        self.assertAlmostEqual(roe.loc[pd.Timestamp("2024-04-29")], 20.0)

    def test_same_day_notice_not_visible(self) -> None:
        events = compute_quality_events(self.fund)
        dates = pd.DatetimeIndex(pd.to_datetime(["2024-04-28", "2024-04-29"]))
        panels = daily_from_notice_events(events, dates, ["000001"], ["roe_annualized"])
        roe = panels["roe_annualized"]["000001"]
        # Same-day announcement must not be used; the prior 2023 annual report (16) remains visible.
        self.assertAlmostEqual(roe.loc[pd.Timestamp("2024-04-28")], 16.0)
        self.assertAlmostEqual(roe.loc[pd.Timestamp("2024-04-29")], 20.0)


class CrossSectionTests(unittest.TestCase):
    def test_rank_direction_and_eligibility(self) -> None:
        raw = pd.DataFrame([[1.0, 2.0, 3.0, 100.0]], columns=list("ABCD"))
        eligible = pd.DataFrame([[True, True, True, False]], columns=list("ABCD"))
        high = cross_section_scores(raw, eligible, +1)
        low = cross_section_scores(raw, eligible, -1)
        self.assertTrue(np.isnan(high.loc[0, "D"]))
        self.assertAlmostEqual(high.loc[0, "A"], 0.0)
        self.assertAlmostEqual(high.loc[0, "B"], 50.0)
        self.assertAlmostEqual(high.loc[0, "C"], 100.0)
        self.assertAlmostEqual(low.loc[0, "A"], 100.0)
        self.assertAlmostEqual(low.loc[0, "C"], 0.0)

    def test_single_name_is_neutral_and_missing_rows_are_nan(self) -> None:
        raw = pd.DataFrame([[1.0, 2.0], [3.0, np.nan]], columns=list("AB"))
        eligible = pd.DataFrame([[True, False], [True, False]], columns=list("AB"))
        scores = cross_section_scores(raw, eligible, +1)
        self.assertAlmostEqual(scores.loc[0, "A"], 50.0)
        self.assertAlmostEqual(scores.loc[1, "A"], 50.0)
        self.assertTrue(np.isnan(scores.loc[0, "B"]))


class DrawdownTests(unittest.TestCase):
    def test_rolling_max_drawdown_magnitude(self) -> None:
        frame = pd.DataFrame({"A": [10.0, 8.0, 12.0, 6.0, 7.0]})
        dd = rolling_max_drawdown(frame, window=4, min_periods=3)
        self.assertAlmostEqual(dd["A"].iloc[3], 0.5)
        self.assertAlmostEqual(dd["A"].iloc[4], 0.5)
        self.assertTrue(np.isnan(dd["A"].iloc[0]))

    def test_monotonic_series_has_zero_drawdown(self) -> None:
        frame = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]})
        dd = rolling_max_drawdown(frame, window=3, min_periods=2)
        self.assertAlmostEqual(dd["A"].iloc[-1], 0.0)


class TotalReturnTests(unittest.TestCase):
    def test_dividend_day_uses_adjusted_pct_change_not_raw_jump(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        raw = pd.DataFrame({"A": [100.0, 90.0, 99.0]}, index=dates)
        # Ex-dividend 10 CNY: exchange-adjusted pct change is 0%, not -10%.
        pct = pd.DataFrame({"A": [np.nan, 0.0, 10.0]}, index=dates)
        tr = build_total_return_close(raw, pct)
        self.assertAlmostEqual(tr["A"].iloc[0], 100.0)
        self.assertAlmostEqual(tr["A"].iloc[1], 100.0)
        self.assertAlmostEqual(tr["A"].iloc[2], 110.0)

    def test_missing_pct_falls_back_to_raw_return(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        raw = pd.DataFrame({"A": [100.0, 101.0]}, index=dates)
        tr = build_total_return_close(raw, None)
        self.assertAlmostEqual(tr["A"].iloc[1] / tr["A"].iloc[0], 1.01)


if __name__ == "__main__":
    unittest.main()
