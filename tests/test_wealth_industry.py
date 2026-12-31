import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from quantlab.wealth.industry import (
    add_concentration_state,
    breadth_metrics,
    cr,
    forward_outcomes,
    hhi,
    industry_map_sql,
    leadership_metrics,
)


class BreadthTests(unittest.TestCase):
    def test_index_vs_typical_stock_example(self):
        # 10 large stocks: +20%, 60% total weight; 90 small stocks: -10%, 40% weight.
        weights = np.r_[np.full(10, 0.06), np.full(90, 0.4 / 90)]
        returns = np.r_[np.full(10, 0.20), np.full(90, -0.10)]
        out = breadth_metrics(weights, returns, top_n=10)
        self.assertAlmostEqual(out["ret_cw"], 0.08, places=12)
        self.assertAlmostEqual(out["ret_ew"], -0.07, places=12)
        self.assertAlmostEqual(out["median_ret"], -0.10, places=12)
        self.assertAlmostEqual(out["up_ratio"], 0.10, places=12)
        self.assertAlmostEqual(out["top_n_contrib"], 0.12, places=12)
        self.assertAlmostEqual(out["top_n_share"], 1.5, places=12)

    def test_top_n_share_can_be_negative(self):
        weights = np.array([0.6, 0.2, 0.2])
        returns = np.array([0.2, -0.5, -0.5])
        out = breadth_metrics(weights, returns, top_n=1)
        self.assertLess(out["ret_cw"], 0)
        self.assertGreater(out["top_n_contrib"], 0)
        self.assertLess(out["top_n_share"], 0)  # leader rises while the rest drags the index down

    def test_hhi_and_cr3(self):
        shares = [0.6, 0.3, 0.1]
        self.assertAlmostEqual(hhi(shares), 0.46)
        self.assertAlmostEqual(cr(shares, 3), 1.0)
        self.assertAlmostEqual(cr(shares, 1), 0.6)


class ReversalStateTests(unittest.TestCase):
    def test_confirmed_high_reversal(self):
        idx = pd.period_range("2020-01", periods=15, freq="M")
        values = [1.0] * 11 + [2.0, 2.0, 2.0, 1.8]
        out = add_concentration_state(pd.DataFrame({"hhi": values}, index=idx), "hhi", window=15, min_periods=5)
        last = out.iloc[-1]
        self.assertEqual(last["hhi_state"], "high")
        self.assertTrue(bool(last["hhi_watch_down"]))
        self.assertTrue(bool(last["hhi_confirmed_down"]))
        self.assertFalse(bool(last["hhi_watch_up"]))

    def test_confirmed_low_reversal(self):
        idx = pd.period_range("2020-01", periods=20, freq="M")
        values = [3.0] * 16 + [2.0, 2.1, 2.2, 2.3]
        out = add_concentration_state(pd.DataFrame({"hhi": values}, index=idx), "hhi", window=20, min_periods=15)
        last = out.iloc[-1]
        self.assertEqual(last["hhi_state"], "low")
        self.assertTrue(bool(last["hhi_watch_up"]))
        self.assertTrue(bool(last["hhi_confirmed_up"]))
        self.assertFalse(bool(last["hhi_watch_down"]))

    def test_high_state_without_direction_is_not_a_flip(self):
        idx = pd.period_range("2020-01", periods=15, freq="M")
        values = [1.0] * 11 + [2.0, 2.0, 2.0, 2.1]
        out = add_concentration_state(pd.DataFrame({"hhi": values}, index=idx), "hhi", window=15, min_periods=5)
        last = out.iloc[-1]
        self.assertEqual(last["hhi_state"], "high")
        self.assertFalse(bool(last["hhi_watch_down"]))
        self.assertFalse(bool(last["hhi_confirmed_down"]))


class ForwardOutcomeTests(unittest.TestCase):
    def test_forward_starts_after_signal_close(self):
        dates = pd.bdate_range("2024-01-01", periods=50)
        daily = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "cw": 0.001,
            "ew": 0.002,
            "up_ratio": 0.6,
        })
        fut = forward_outcomes(daily, [dates[0].strftime("%Y-%m-%d")], horizons=(1,))
        self.assertAlmostEqual(fut.iloc[0]["fwd1m_cw"], 1.001 ** 21 - 1, places=12)
        self.assertAlmostEqual(fut.iloc[0]["fwd1m_ew"], 1.002 ** 21 - 1, places=12)
        self.assertAlmostEqual(fut.iloc[0]["fwd1m_ew_minus_cw"], (1.002 ** 21 - 1) - (1.001 ** 21 - 1), places=12)
        self.assertAlmostEqual(fut.iloc[0]["fwd1m_upratio"], 0.6)
        late = forward_outcomes(daily, [dates[-5].strftime("%Y-%m-%d")], horizons=(1,))
        self.assertTrue(np.isnan(late.iloc[0]["fwd1m_cw"]))


class LeadershipTests(unittest.TestCase):
    def test_structural_and_return_leadership_flip(self):
        yms = ["2024-01", "2024-02", "2024-03"]
        names = [f"I{i}" for i in range(12)]
        rows = []
        for t, ym in enumerate(yms):
            for i, name in enumerate(names):
                if i >= 10:
                    weight = 0.005
                    ret = 0.0
                else:
                    leader = f"I{t}"
                    weight = 0.2 if name == leader else 0.79 / 9
                    ret = 0.10 if name == leader else 0.01 * (i + 1) / 10
                rows.append({"ym": ym, "industry": name, "n": 100, "w_mcap": weight, "ret": ret})
        out = leadership_metrics(pd.DataFrame(rows))
        self.assertEqual(out.loc["2024-01", "top1_mcap_industry"], "I0")
        self.assertEqual(out.loc["2024-02", "top1_mcap_industry"], "I1")
        self.assertTrue(bool(out.loc["2024-02", "top1_mcap_changed"]))
        self.assertFalse(bool(out.loc["2024-01", "top1_mcap_changed"]))
        self.assertEqual(out.loc["2024-02", "top1_ret_industry"], "I1")
        self.assertTrue(bool(out.loc["2024-02", "top1_ret_changed"]))
        self.assertEqual(out.loc["2024-03", "top1_ret_industry"], "I2")
        self.assertTrue(np.isnan(out.loc["2024-01", "ret_rank_corr_1m"]))
        self.assertTrue(np.isfinite(out.loc["2024-03", "ret_rank_corr_1m"]))


class IndustryMapTests(unittest.TestCase):
    def test_latest_pit_industry_and_csrc_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            panel = root / "factor_panel.parquet"
            snap = root / "industry_snapshot"
            snap.mkdir()
            pd.DataFrame([
                {"code": "sh.600001", "date": "2020-01-02", "industry": "旧行业"},
                {"code": "sh.600001", "date": "2026-12-31", "industry": "新行业"},
                {"code": "sz.000002", "date": "2026-12-31", "industry": None},
            ]).to_parquet(panel, index=False)
            pd.DataFrame([
                {"code": "sh.600001", "update_date": "2026-12-28", "industry": "银行"},
                {"code": "sz.000002", "update_date": "2026-12-28", "industry": "C39计算机"},
            ]).to_parquet(snap / "part.parquet", index=False)
            con = duckdb.connect()
            rows = con.execute(industry_map_sql(panel, snap)).fetchall()
            con.close()
            got = {r[0]: (r[1], r[2]) for r in rows}
            self.assertEqual(got["sh.600001"], ("新行业", "sw_latest"))
            self.assertEqual(got["sz.000002"], ("C39计算机", "csrc_fallback"))


class ADataQualityTests(unittest.TestCase):
    def test_early_2020_sample_is_not_single_stock(self):
        root = Path(__file__).resolve().parents[1] / "reports" / "wealth"
        monthly_path = root / "industry_concentration_monthly.csv"
        cov_path = root / "industry_coverage_month_end.csv"
        if not monthly_path.exists() or not cov_path.exists():
            self.skipTest("A-layer outputs absent")
        m = pd.read_csv(monthly_path)
        cov = pd.read_csv(cov_path)
        self.assertTrue((m["n_stock"] >= 1000).all(), "A-layer month fell below 1,000 stocks")
        early = m[m["ym"].between("2019-08", "2020-03")]
        self.assertGreaterEqual(early["n_stock"].min(), 3000)
        self.assertGreaterEqual(cov["coverage"].min(), 0.90)
        self.assertTrue(cov["sample_ok"].astype(bool).all())


if __name__ == "__main__":
    unittest.main()
