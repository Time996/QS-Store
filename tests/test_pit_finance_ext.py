from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab import pit_finance_ext as ext
from quantlab.pipeline import pit_fill

ROOT = Path(__file__).resolve().parents[1]


class PitFinanceExtTests(unittest.TestCase):
    def test_quarter_helpers(self) -> None:
        self.assertEqual(ext.quarter_date("2019Q1"), "20190331")
        self.assertEqual(ext.quarter_date("2026Q3"), "20260930")
        self.assertEqual(ext.quarter_label("2025-12-31"), "2025Q4")
        self.assertEqual(ext.QUARTERS[0], "2019Q1")
        self.assertEqual(ext.QUARTERS[-1], "2026Q3")
        self.assertEqual(len(ext.QUARTERS), 31)

    def test_balance_normalize_pit(self) -> None:
        raw = pd.DataFrame({
            "股票代码": ["1", "2", "3"],
            "股票简称": ["A", "B", "C"],
            "资产-总资产": [100.0, 200.0, 300.0],
            "负债-总负债": [40.0, 80.0, 120.0],
            "股东权益合计": [60.0, 120.0, 180.0],
            "资产负债率": [40.0, 40.0, 40.0],
            "资产-货币资金": [10.0, 20.0, 30.0],
            "资产-应收账款": [5.0, 6.0, 7.0],
            "资产-存货": [8.0, 9.0, 10.0],
            "公告日期": ["2024-04-30", "2024-03-01", None],
        })
        out = ext.normalize_balance(raw, "20240331")
        self.assertEqual(out["code6"].tolist(), ["000001"])
        self.assertEqual(out.loc[0, "effective_date"], "2024-05-01")
        self.assertEqual(out.loc[0, "total_assets"], 100.0)
        self.assertEqual(out.loc[0, "debt_ratio_bs"], 40.0)
        self.assertEqual(out.loc[0, "report_date"], "2024-03-31")
        # Notice date before report date and missing notices are quarantined.
        self.assertFalse(out["code6"].isin(["000002", "000003"]).any())

    def test_cashflow_and_dividend_normalize(self) -> None:
        raw = pd.DataFrame({
            "股票代码": ["600000"], "股票简称": ["浦发银行"],
            "经营性现金流-现金流量净额": [123.0], "公告日期": ["2025-04-29"],
        })
        cf = ext.normalize_cashflow(raw, "20250331")
        self.assertEqual(cf.loc[0, "code6"], "600000")
        self.assertEqual(cf.loc[0, "effective_date"], "2025-04-30")
        self.assertEqual(cf.loc[0, "ocf_cum"], 123.0)

        raw = pd.DataFrame({
            "代码": ["1", "1", "2"], "名称": ["A", "A", "B"],
            "现金分红-现金分红比例": [10.0, 5.0, 3.0],
            "现金分红-股息率": [0.02, 0.01, 0.03],
            "每股收益": [1.0, 1.0, 0.5], "总股本": [100.0, 100.0, 200.0],
            "预案公告日": ["2024-03-01", "2024-03-01", "2024-03-01"],
            "最新公告日期": ["2024-06-01", "2024-06-01", "2024-06-01"],
            "股权登记日": ["2024-06-19", "2024-06-19", "2024-06-19"],
            "除权除息日": ["2024-06-20", np.nan, "2024-07-01"],
            "方案进度": ["实施分配", "董事会预案", "实施分配"],
        })
        div = ext.normalize_dividends(raw, "20231231")
        self.assertEqual(len(div), 2)
        self.assertAlmostEqual(float(div.loc[div["code6"] == "000001", "cash_per_share"].iloc[0]), 1.0)
        self.assertEqual(div["progress"].tolist(), ["实施分配", "实施分配"])
        self.assertTrue(div["ex_date"].notna().all())

    def test_report_asof_and_factor_formulas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pd.DataFrame({
                "code6": ["000001", "000001", "000001"],
                "report_date": ["2024-03-31", "2024-12-31", "2025-03-31"],
                "effective_date": ["2024-04-30", "2025-04-30", "2025-04-30"],
                "net_profit": [20.0, 80.0, 25.0],
            }).to_parquet(tmp / "fundamentals_pit.parquet", index=False)
            pd.DataFrame({
                "code6": ["000001", "000001", "000001"],
                "report_date": ["2024-03-31", "2024-12-31", "2025-03-31"],
                "effective_date": ["2024-04-30", "2025-04-30", "2025-04-30"],
                "total_assets": [100.0, 105.0, 110.0],
                "total_liabilities": [45.0, 48.0, 50.0],
                "total_equity": [55.0, 57.0, 60.0],
                "debt_ratio_bs": [45.0, 45.7, 45.5],
            }).to_parquet(tmp / "balance_pit.parquet", index=False)
            pd.DataFrame({
                "code6": ["000001", "000001", "000001"],
                "report_date": ["2024-03-31", "2024-12-31", "2025-03-31"],
                "effective_date": ["2024-04-30", "2025-04-30", "2025-04-30"],
                "ocf_cum": [10.0, 30.0, 20.0],
            }).to_parquet(tmp / "cashflow_pit.parquet", index=False)
            pd.DataFrame({
                "code6": ["000001"], "report_date": ["2024-12-31"],
                "cash_per_share": [0.5], "total_shares": [100.0],
                "ex_date": ["2025-06-20"], "cash_per_10": [5.0],
            }).to_parquet(tmp / "dividend_events.parquet", index=False)
            old = pit_fill.CURATED
            pit_fill.CURATED = tmp
            try:
                tables = pit_fill.load_report_tables()
                ag = tables["asset_growth"]
                row = ag[ag["report_date"] == "2025-03-31"].iloc[0]
                self.assertAlmostEqual(float(row["value"]), 0.10, places=10)
                ac = tables["accruals"]
                row = ac[ac["report_date"] == "2025-03-31"].iloc[0]
                self.assertAlmostEqual(float(row["value"]), (25.0 - 20.0) / 110.0, places=10)
                dr = tables["debt_ratio"]
                row = dr[dr["report_date"] == "2025-03-31"].iloc[0]
                self.assertAlmostEqual(float(row["value"]), 50.0 / 110.0, places=10)
                po = tables["payout_ratio"]
                row = po[po["report_date"] == "2024-12-31"].iloc[0]
                self.assertAlmostEqual(float(row["value"]), 0.625, places=10)
                self.assertEqual(row["effective_date"], "2025-06-20")
                # As-of: a later report is not visible before its effective date.
                asof = pit_fill._asof(tables["debt_ratio"], "2025-04-30")
                self.assertAlmostEqual(float(asof.iloc[0]["value"]), 50.0 / 110.0, places=10)
                # Build the monthly panel with a synthetic close series.
                closes = pd.DataFrame({
                    "date": ["2025-05-31", "2025-06-30"],
                    "code": ["sh.600000", "sh.600000"],
                    "close": [10.0, 10.0],
                })
                panel = pit_fill.build_monthly_panel(
                    tables, ["2025-05-31", "2025-06-30"], ["sh.600000"],
                    {"sh.600000": "000001"}, closes)
                may = panel[panel["date"] == "2025-05-31"].iloc[0]
                jun = panel[panel["date"] == "2025-06-30"].iloc[0]
                self.assertAlmostEqual(float(may["asset_growth"]), 0.10, places=10)
                self.assertAlmostEqual(float(may["accruals"]), 5.0 / 110.0, places=10)
                self.assertAlmostEqual(float(may["debt_ratio"]), 50.0 / 110.0, places=10)
                self.assertTrue(pd.isna(may["payout_ratio"]))
                self.assertEqual(float(may["dividend_yield"]), 0.0)
                self.assertAlmostEqual(float(jun["payout_ratio"]), 0.625, places=10)
                self.assertAlmostEqual(float(jun["dividend_yield"]), 0.05, places=10)
            finally:
                pit_fill.CURATED = old


class PitFillReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "pit_fill_study.json").read_text(encoding="utf-8"))
        cls.a = pd.read_csv(ROOT / "reports" / "pit_fill_audit.csv")
        cls.es = json.loads((ROOT / "reports" / "evaluation_standard_v1.json").read_text(encoding="utf-8"))
        cls.reg = json.loads((ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
        cls.wl = json.loads((ROOT / "data_lake" / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))

    def test_counts_and_no_promotion(self) -> None:
        self.assertEqual(self.d["summary"]["n_factors"], 5)
        self.assertEqual(self.d["summary"]["rating_counts"], {"A": 1, "B": 0, "C": 2, "D": 2})
        self.assertEqual(self.d["summary"]["A_factors"], ["accruals"])
        self.assertTrue(self.d["summary"]["no_promotion"])
        self.assertEqual(self.d["summary"]["p4_full"], 0)
        self.assertEqual(self.d["summary"]["whitelist_active"], [])
        self.assertEqual(self.d["summary"]["factor_count_unchanged"], 691)
        self.assertEqual(self.d["summary"]["strategy_count_unchanged"], 50)
        self.assertEqual(self.d["summary"]["novelty_pass_count"], 5)
        self.assertEqual(self.d["summary"]["g1_pass_count"], 3)
        self.assertEqual(self.d["summary"]["g2a_pass_count"], 1)
        self.assertEqual(self.d["summary"]["g2b_pass_count"], 1)
        self.assertEqual(self.d["data_quality"]["truncation"]["allclose_1e-8"], True)
        self.assertEqual(self.d["data_quality"]["truncation"]["max_abs_diff"], 0.0)
        self.assertGreater(self.d["data_quality"]["truncation"]["rows_compared"], 200000)
        for name in ("SUE", "float_mktcap", "PIT industry", "delisted", "first-release"):
            self.assertTrue(any(name.lower() in x.lower() for x in self.d["data_quality"]["remaining_gaps"]))

    def test_rating_gates_recompute(self) -> None:
        a = self.a.copy()
        g1 = (
            (a["coverage_full"] >= 0.80)
            & (a["mean_ic_full"].abs() >= 0.01)
            & (a["t_full"].abs() >= 2.0)
            & (a["q_full"] <= 0.10)
            & (a["block_p_full"] <= 0.10)
            & (a["sign_consistent_rate"] >= 0.55)
            & a["early_late_same_sign"].astype(bool)
        )
        g2a = (
            (a["expected_sign"] != 0)
            & (a["oriented_incremental_ic_full"] > 0)
            & (a["oriented_incremental_t"] >= 2.0)
            & (a["mean_abs_corr_existing32"] <= 0.85)
        )
        g2b = (
            (a["expected_sign"] != 0)
            & (a["oriented_incremental_ext_ic_full"] > 0)
            & (a["oriented_incremental_ext_t"] >= 2.0)
        )
        novelty = a["novelty_pass"].astype(bool)
        sign = a["sign_confirmed"].astype(bool)
        ar = g1 & sign & g2a & g2b & novelty
        br = g1 & sign & g2a & ~ar
        cr = g1 & ~ar & ~br
        rating = np.select([ar, br, cr], ["A", "B", "C"], default="D")
        for col, expected in (("g1_pass", g1), ("g2a_pass", g2a), ("g2b_pass", g2b)):
            np.testing.assert_array_equal(a[col].astype(bool).to_numpy(), expected.to_numpy())
        np.testing.assert_array_equal(a["rating"].to_numpy(), rating)
        self.assertEqual(int(g1.sum()), 3)
        self.assertEqual(int(g2a.sum()), 1)
        self.assertEqual(int(g2b.sum()), 1)
        self.assertEqual(a.loc[ar, "factor"].tolist(), ["accruals"])
        by = {r["factor"]: r for r in self.d["factor_scorecard"]}
        for f in self.d["factor_scorecard"]:
            self.assertFalse(f["promotion_ready"])
            self.assertFalse(f["gates"]["G3_full"])
        self.assertEqual(by["accruals"]["rating"], "A")
        self.assertEqual(by["dividend_yield"]["rating"], "C")
        self.assertEqual(by["payout_ratio"]["rating"], "C")
        self.assertEqual(by["asset_growth"]["rating"], "D")
        self.assertEqual(by["debt_ratio"]["rating"], "D")

    def test_key_metrics_and_data_coverage(self) -> None:
        b = {r["factor"]: r for r in self.d["factor_scorecard"]}
        ac = b["accruals"]
        self.assertAlmostEqual(ac["mean_ic_full"], -0.018408, places=5)
        self.assertAlmostEqual(ac["t_full"], -2.481, places=2)
        self.assertAlmostEqual(ac["q_full"], 0.048826, places=5)
        self.assertAlmostEqual(ac["block_p_full"], 0.005003, places=5)
        self.assertAlmostEqual(ac["sign_consistent_rate"], 0.65, places=4)
        self.assertAlmostEqual(ac["incremental_t"], -2.516, places=2)
        self.assertAlmostEqual(ac["incremental_ext_t"], -2.412, places=2)
        self.assertAlmostEqual(ac["max_factor_mean_abs_corr_691"], 0.46976, places=4)
        self.assertEqual(ac["max_factor_mean_abs_corr_691_name"], "ocf_to_eps")
        self.assertTrue(ac["novelty_pass"])
        self.assertTrue(ac["sign_confirmed"])
        dy = b["dividend_yield"]
        self.assertAlmostEqual(dy["mean_ic_full"], 0.033941, places=5)
        self.assertAlmostEqual(dy["incremental_t"], 0.781, places=2)
        self.assertEqual(dy["rating"], "C")
        po = b["payout_ratio"]
        self.assertAlmostEqual(po["mean_ic_full"], 0.015311, places=5)
        self.assertAlmostEqual(po["incremental_t"], 1.380, places=2)
        self.assertEqual(po["max_factor_mean_abs_corr_691_name"], "ep_ttm")
        ag = b["asset_growth"]
        self.assertAlmostEqual(ag["t_full"], -1.734, places=2)
        self.assertAlmostEqual(ag["block_p_full"], 0.10005, places=4)
        self.assertEqual(ag["rating"], "D")
        self.assertAlmostEqual(self.d["data_sources"]["balance"]["rows"], 151399, places=0)
        self.assertAlmostEqual(self.d["data_sources"]["cashflow"]["rows"], 154763, places=0)
        self.assertAlmostEqual(self.d["data_sources"]["dividends"]["rows"], 28041, places=0)
        self.assertEqual(self.d["data_sources"]["balance"]["quarters"], 31)
        for f in self.d["factor_scorecard"]:
            self.assertGreaterEqual(f["coverage_full"], 0.80)
            self.assertFalse(f["promotion_ready"])

    def test_evaluation_registry_pages_and_docs(self) -> None:
        self.assertEqual(self.es["summary"]["pit_fill_ratings"], {"A": 1, "B": 0, "C": 2, "D": 2})
        self.assertEqual(self.es["summary"]["pit_fill_A_factors"], ["accruals"])
        self.assertEqual(self.es["summary"]["pit_fill_B_factors"], [])
        self.assertIn("data_completion_layer", self.es["rubric"])
        self.assertEqual(self.es["pit_fill"]["summary"]["rating_counts"], {"A": 1, "B": 0, "C": 2, "D": 2})
        self.assertEqual(len(self.es["pit_fill"]["factor_scorecard"]), 5)
        # Frozen counts stay intact.
        self.assertEqual(self.es["summary"]["factor_ratings"], {"S": 0, "A": 27, "B": 550, "C": 57, "D": 57})
        self.assertEqual(self.es["summary"]["strategy_ratings"], {"A": 0, "B": 2, "B0": 4, "C": 44, "D": 0})
        self.assertEqual(self.reg["factor_count"], 923)
        self.assertEqual(self.reg["status_counts"], {"pending_audit": 676, "planned_import": 192,
                                                     "legacy_unverified": 47, "planned": 7, "banned": 1})
        self.assertEqual(self.reg["pit_fill"]["factor_count"], 5)
        self.assertTrue(self.reg["pit_fill"]["separate_from_691_and_923"])
        self.assertTrue(all(e["allowed_in_new_research"] is False for e in self.reg["pit_fill"]["factors"]))
        self.assertTrue(all(e["promotion_ready"] is False for e in self.reg["pit_fill"]["factors"]))
        self.assertEqual(self.wl["active"], [])
        page = (ROOT / "reports" / "factors.html").read_text(encoding="utf-8")
        for text in ("基本面数据补全 v1", "accruals", "dividend_yield", "SUE"):
            self.assertIn(text, page)
        self.assertNotIn("{{", page)
        home = (ROOT / "reports" / "index.html").read_text(encoding="utf-8")
        self.assertIn("基本面数据补全 v1", home)
        report = (ROOT / "docs" / "基本面数据补全_v1.md").read_text(encoding="utf-8")
        for text in ("93/93", "151,399", "154,763", "28,041", "accruals", "A 1", "SUE",
                     "float_mktcap", "PIT 行业", "不晋升"):
            self.assertIn(text, report)
        prereg = (ROOT / "docs" / "基本面数据补全_预注册.md").read_text(encoding="utf-8")
        for text in ("资产负债表", "现金流", "分红", "asset_growth", "accruals", "payout_ratio", "sue"):
            self.assertIn(text, prereg)


if __name__ == "__main__":
    unittest.main()
