from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from quantlab.pipeline import accrual_enhance as ae

ROOT = Path(__file__).resolve().parents[1]


class AccrualEnhanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "accrual_enhance_study.json").read_text(encoding="utf-8"))
        cls.audit = pd.read_csv(ROOT / "reports" / "accrual_enhance_audit.csv")
        cls.p = json.loads((ROOT / "reports" / "accrual_enhance_portfolio_study.json").read_text(encoding="utf-8"))
        cls.res = pd.read_csv(ROOT / "reports" / "accrual_enhance_portfolio_results.csv")
        cls.es = json.loads((ROOT / "reports" / "evaluation_standard_v1.json").read_text(encoding="utf-8"))
        cls.reg = json.loads((ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))

    def test_accrual_factor_audit(self) -> None:
        self.assertEqual(self.d["summary"]["rating_counts"], {"A": 2, "B": 0, "C": 0, "D": 2})
        self.assertEqual(set(self.d["summary"]["A_factors"]), {"accruals_ps", "accruals_sales"})
        self.assertEqual(set(self.d["summary"]["D_factors"]), {"accruals_ttm", "accruals_annual"})
        self.assertEqual(self.d["summary"]["g1_pass_count"], 2)
        self.assertEqual(self.d["summary"]["g2a_pass_count"], 2)
        self.assertEqual(self.d["summary"]["g2b_pass_count"], 2)
        self.assertEqual(self.d["summary"]["novelty_pass_count"], 4)
        self.assertEqual(len(self.audit), 4)
        ratings = dict(zip(self.audit["factor"], self.audit["rating"]))
        self.assertEqual(ratings, {"accruals_ttm": "D", "accruals_annual": "D",
                                   "accruals_ps": "A", "accruals_sales": "A"})
        self.assertAlmostEqual(self.audit.loc[self.audit.factor == "accruals_ps", "mean_ic_full"].iloc[0], -0.020107, places=5)
        self.assertAlmostEqual(self.audit.loc[self.audit.factor == "accruals_sales", "mean_ic_full"].iloc[0], -0.017154, places=5)
        self.assertAlmostEqual(self.audit.loc[self.audit.factor == "accruals_ttm", "coverage_early"].iloc[0], 0.5898, places=4)
        self.assertAlmostEqual(self.audit.loc[self.audit.factor == "accruals_annual", "coverage_early"].iloc[0], 0.269, places=4)
        self.assertFalse(bool(self.audit.loc[self.audit.factor == "accruals_annual", "early_late_same_sign"].iloc[0]))
        self.assertTrue(self.d["summary"]["no_promotion"])
        self.assertEqual(self.d["summary"]["factor_count_unchanged"], 691)
        self.assertEqual(self.d["summary"]["strategy_count_unchanged"], 50)
        self.assertEqual(self.d["summary"]["p4_full"], 0)
        self.assertEqual(self.d["summary"]["whitelist_active"], [])
        self.assertTrue(self.d["data_quality"]["truncation"]["allclose_1e-8"])
        self.assertEqual(self.d["data_quality"]["truncation"]["max_abs_diff"], 0.0)
        self.assertEqual(self.d["data_quality"]["truncation"]["nan_mismatch"], 0)
        self.assertEqual(self.d["data_quality"]["truncation"]["rows_compared"], 229740)

    def test_asof_pit_and_truncation_with_synthetic_tables(self) -> None:
        # Report A is visible on 2023-05-01; report B is only visible on 2023-08-01.
        base = pd.DataFrame({
            "code6": ["000001", "000001"],
            "report_date": ["2023-03-31", "2023-06-30"],
            "effective_date": ["2023-05-01", "2023-08-01"],
            "value": [0.1, 0.2],
        })
        tables = {k: base.copy() for k in ae.NAMES}
        dates = ["2023-06-30", "2023-07-31", "2023-08-31"]
        codes = ["000001.SZ"]
        panel = ae.build_panel(tables, dates, codes, {"000001.SZ": "000001"})
        got = dict(zip(panel["date"], panel["accruals_ttm"]))
        # Before B's effective date only A is used; after it, B is used.
        self.assertAlmostEqual(got["2023-06-30"], 0.1)
        self.assertAlmostEqual(got["2023-07-31"], 0.1)
        self.assertAlmostEqual(got["2023-08-31"], 0.2)
        trunc = ae._truncation(tables, dates, codes, {"000001.SZ": "000001"}, cutoff="2023-06-30")
        self.assertTrue(trunc["allclose_1e-8"])
        self.assertEqual(trunc["max_abs_diff"], 0.0)
        self.assertEqual(trunc["nan_mismatch"], 0)
        self.assertEqual(trunc["rows_compared"], 1)

    def test_portfolio_primary_secondary_and_sensitivity_fail(self) -> None:
        self.assertFalse(self.p["summary"]["primary_pass"])
        self.assertFalse(self.p["summary"]["secondary_pass"])
        self.assertTrue(self.p["summary"]["exploratory_same_sample"])
        self.assertTrue(self.p["summary"]["no_promotion"])
        self.assertEqual(self.p["summary"]["primary"], "TTM10_high")
        self.assertEqual(self.p["summary"]["secondary"], "Annual10_high")
        self.assertAlmostEqual(self.p["summary"]["primary_annual"], 0.2299, places=4)
        self.assertAlmostEqual(self.p["summary"]["primary_benchmark"], 0.2514, places=4)
        self.assertAlmostEqual(self.p["summary"]["primary_annual_diff_pp"], -2.15, places=2)
        self.assertAlmostEqual(self.p["summary"]["secondary_annual_diff_pp"], -5.01, places=2)
        for key, diff in (("PS10_high", -6.77), ("Sales10_high", -8.39)):
            self.assertAlmostEqual(self.p["comparisons"][key]["annual_diff_pp"], diff, places=2)
        self.assertEqual(self.p["design"]["profile"], "high")
        self.assertEqual(self.p["design"]["weight"], 0.10)
        self.assertEqual(self.p["design"]["accounts"], ["TTM10_high", "Annual10_high", "PS10_high", "Sales10_high"])
        self.assertEqual(self.p["design"]["trial_accounting"]["conservative_trials"], 134)
        self.assertEqual(self.p["design"]["trial_accounting"]["new_accounts"], 4)
        w0 = self.p["v6_reconstruction_check_w0"]
        for col in ("accruals_ttm", "accruals_annual", "accruals_ps", "accruals_sales"):
            self.assertTrue(w0[col]["picks_same_all_48"])
            self.assertEqual(w0[col]["max_weight_diff"], 0.0)
            self.assertAlmostEqual(w0[col]["zero_cagr"], 0.2514, places=4)
            self.assertAlmostEqual(w0[col]["published"], 0.2514, places=4)
            self.assertEqual(w0[col]["abs_diff"], 0.0)
        self.assertEqual(len(self.res), 5)
        new = self.res[self.res["strategy"].str.endswith("10_high") & (self.res["strategy"] != "v6_monthly_high")]
        self.assertEqual(set(new["strategy"]), {"TTM10_high", "Annual10_high", "PS10_high", "Sales10_high"})
        self.assertTrue((new["dsr_4"] == 0).all() and (new["dsr_134"] == 0).all())
        self.assertTrue((new["vs_v6_annual_pp"] < 0).all())

    def test_evaluation_registry_pages_and_docs(self) -> None:
        self.assertEqual(self.es["summary"]["accrual_enhance_ratings"], {"A": 2, "B": 0, "C": 0, "D": 2})
        self.assertEqual(set(self.es["summary"]["accrual_enhance_A_factors"]), {"accruals_ps", "accruals_sales"})
        self.assertFalse(self.es["summary"]["accrual_enhance_primary_pass"])
        self.assertAlmostEqual(self.es["summary"]["accrual_enhance_primary_diff_pp"], -2.15, places=2)
        self.assertAlmostEqual(self.es["summary"]["accrual_enhance_secondary_diff_pp"], -5.01, places=2)
        self.assertIn("accrual_enhancement_layer", self.es["rubric"])
        self.assertEqual(self.es["rubric"]["accrual_enhancement_layer"]["ratings"]["A"], 2)
        self.assertEqual(self.es["accrual_enhance"]["summary"]["rating_counts"], {"A": 2, "B": 0, "C": 0, "D": 2})
        self.assertEqual(self.es["summary"]["factor_ratings"], {"S": 0, "A": 27, "B": 550, "C": 57, "D": 57})
        self.assertEqual(self.es["summary"]["strategy_ratings"], {"A": 0, "B": 2, "B0": 4, "C": 44, "D": 0})
        self.assertEqual(self.reg["accrual_enhance"]["factor_count"], 4)
        self.assertTrue(self.reg["accrual_enhance"]["separate_from_691_and_923"])
        self.assertTrue(all(e["allowed_in_new_research"] is False for e in self.reg["accrual_enhance"]["factors"]))
        self.assertTrue(all(e["promotion_ready"] is False for e in self.reg["accrual_enhance"]["factors"]))
        self.assertEqual(self.reg["factor_count"], 923)
        page = (ROOT / "reports" / "factors.html").read_text(encoding="utf-8")
        for text in ("accruals 信号增强 v1", "负结果", "TTM10", "−2.15pp", "accruals_ps"):
            self.assertIn(text, page)
        home = (ROOT / "reports" / "index.html").read_text(encoding="utf-8")
        self.assertIn("accruals 信号增强 v1", home)
        report = (ROOT / "docs" / "accrual信号增强_v1.md").read_text(encoding="utf-8")
        for text in ("A 2 / B 0 / C 0 / D 2", "TTM10_high", "−2.15pp", "−0.79pp", "不晋升", "没有增强 v6", "accruals_ps"):
            self.assertIn(text, report)


if __name__ == "__main__":
    unittest.main()
