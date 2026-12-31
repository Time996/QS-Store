import unittest

import numpy as np
import pandas as pd

from quantlab.factorlab.pit import (
    add_factors, asof_fundamentals, evaluate, forward_returns, month_ends,
)


class PitLabTests(unittest.TestCase):
    def test_month_ends_are_last_sessions(self):
        dates = pd.Series(pd.to_datetime([
            "2020-01-02", "2020-01-23", "2020-02-03", "2020-02-28", "2020-03-02",
            "2020-03-31", "2020-04-01",
        ]))
        out = month_ends(dates, "2020-01-01", "2020-03-31")
        self.assertEqual(out.tolist(), list(pd.to_datetime(["2020-01-23", "2020-02-28", "2020-03-31"])))

    def test_forward_return_is_twenty_sessions(self):
        dates = pd.bdate_range("2020-01-01", periods=24)
        pct = pd.DataFrame({"x": np.full(len(dates), 1.0), "y": np.zeros(len(dates))}, index=dates)
        got = forward_returns(pct, pd.Series([dates[0]]))
        self.assertEqual(len(got), 2)
        self.assertAlmostEqual(got.loc[got.code == "x", "fwd20"].iloc[0], 1.01 ** 20 - 1, places=10)
        self.assertAlmostEqual(got.loc[got.code == "y", "fwd20"].iloc[0], 0.0, places=10)

    def test_asof_uses_notice_date_not_future(self):
        panel = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-31", "2020-02-28"]),
            "code": ["sz.000001", "sz.000001"],
        })
        fund = pd.DataFrame({
            "code6": ["000001", "000001"],
            "notice_date": ["2020-01-10", "2020-02-15"],
            "report_date": ["2019-09-30", "2019-12-31"],
            "industry": ["银行", "银行"],
            "roe": [1.0, 2.0],
        })
        out = asof_fundamentals(panel, fund)
        self.assertEqual(out.loc[0, "roe"], 1.0)
        self.assertEqual(out.loc[1, "roe"], 2.0)
        # A later announcement never appears at an earlier signal date.
        self.assertTrue((pd.to_datetime(out["notice_date"]) <= pd.to_datetime(out["date"])).all())

    def test_add_factors_orientation_and_composite(self):
        d = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-31"] * 4),
            "close": [10., 10., 10., 10.],
            "revenue": [100., 200., 300., 400.],
            "net_profit": [10., 20., 30., 5.],
            "ocf_ps": [1., 1., 1., 1.],
            "eps": [0.5, 1., 2., 0.1],
            "bps": [5., 5., 5., 5.],
            "roe": [1., 2., 3., 4.],
            "gross_margin": [10., 20., 30., 5.],
            "revenue_yoy": [1., 2., 3., 4.],
            "net_profit_yoy": [2., 4., 1., 3.],
        })
        add_factors(d)
        for f in ("net_margin", "cash_quality", "earnings_yield", "book_yield",
                  "quality", "growth", "value", "quality_growth", "all"):
            self.assertIn(f, d.columns)
        self.assertTrue(d["net_margin"].between(-1, 1).all())
        self.assertTrue(d["quality"].between(-1, 1).all())
        self.assertEqual(d["quality"].isna().sum(), 0)

    def test_evaluate_detects_positive_cross_section(self):
        rng = np.random.default_rng(19)
        rows = []
        for date in pd.bdate_range("2020-01-31", periods=4, freq="ME"):
            n = 180
            x = rng.normal(size=n)
            rows.append(pd.DataFrame({
                "date": date,
                "code": [f"sz.{i:06d}" for i in range(n)],
                "industry": ["A" if i % 2 else "B" for i in range(n)],
                "adv20": rng.uniform(5e7, 5e8, n),
                "book_yield": x,
                "fwd20": 0.01 + 0.01 * x + rng.normal(scale=0.01, size=n),
            }))
        panel = pd.concat(rows, ignore_index=True)
        detail, summary = evaluate(panel, ["book_yield"])
        self.assertFalse(detail.empty)
        self.assertGreater(float(detail["ic"].mean()), 0.5)
        self.assertGreater(float(detail["high_adj"].mean()), 0)
        self.assertEqual(summary["months"], 4)
        self.assertEqual(len(summary["factors"]), 1)


if __name__ == "__main__":
    unittest.main()
