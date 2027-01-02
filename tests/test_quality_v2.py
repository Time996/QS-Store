from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class QualityV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "quality_v2_study.json").read_text(encoding="utf-8"))
        cls.audit = pd.read_csv(ROOT / "reports" / "quality_v2_audit.csv")
        cls.p = json.loads((ROOT / "reports" / "quality_v2_portfolio_study.json").read_text(encoding="utf-8"))
        cls.c2 = json.loads((ROOT / "reports" / "quality_cycle2_portfolio_study.json").read_text(encoding="utf-8"))
        cls.es = json.loads((ROOT / "reports" / "evaluation_standard_v1.json").read_text(encoding="utf-8"))
        cls.reg = json.loads((ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))

    def test_quality_factor_audit(self) -> None:
        self.assertEqual(self.d["summary"]["rating_counts"], {"A": 0, "B": 0, "C": 0, "D": 6})
        self.assertEqual(self.d["summary"]["F_quality_rating"], "D")
        self.assertEqual(len(self.audit), 6)
        self.assertEqual(self.audit["rating"].tolist(), ["D"] * 6)
        self.assertAlmostEqual(self.audit.loc[self.audit.factor == "gross_profitability", "mean_ic_full"].iloc[0], -0.011617, places=5)
        self.assertAlmostEqual(self.audit.loc[self.audit.factor == "gross_profitability", "incremental_t"].iloc[0], 2.154, places=2)
        self.assertAlmostEqual(self.audit.loc[self.audit.factor == "gross_margin_change", "incremental_t"].iloc[0], 2.897, places=2)
        fq = self.d["F_quality"]["record"]
        self.assertAlmostEqual(fq["mean_ic_full"], 0.008051, places=5)
        self.assertAlmostEqual(fq["t_full"], 0.77, places=2)
        self.assertEqual(fq["rating"], "D")
        self.assertTrue(self.d["summary"]["no_promotion"])
        self.assertEqual(self.d["summary"]["factor_count_unchanged"], 691)
        self.assertEqual(self.d["summary"]["strategy_count_unchanged"], 50)
        self.assertTrue(self.d["data_quality"]["truncation"]["allclose_1e-8"])

    def test_cycle1_portfolio_failure(self) -> None:
        self.assertFalse(self.p["summary"]["primary_pass"])
        self.assertFalse(self.p["summary"]["secondary_pass"])
        self.assertAlmostEqual(self.p["summary"]["primary_annual"], 0.2243, places=4)
        self.assertAlmostEqual(self.p["summary"]["primary_benchmark_annual"], 0.2514, places=4)
        self.assertAlmostEqual(self.p["summary"]["primary_annual_diff_pp"], -2.71, places=2)
        self.assertAlmostEqual(self.p["summary"]["secondary_annual_diff_pp"], -1.25, places=2)
        for profile in ("high", "balanced"):
            w0 = self.p["v6_reconstruction_check_w0"][profile]
            self.assertTrue(w0["picks_same_all_48"])
            self.assertEqual(w0["max_weight_diff"], 0.0)
            self.assertEqual(w0["max_abs_net_diff"], 0.0)
            self.assertEqual(w0["abs_diff"], 0.0)
        res = pd.read_csv(ROOT / "reports" / "quality_v2_portfolio_results.csv")
        self.assertEqual(len(res), 6)
        new = res[res["strategy"].str.startswith(("Q10_", "Q20_"))]
        self.assertTrue((new["dsr_4"] == 0).all() and (new["dsr_126"] == 0).all())
        self.assertEqual(self.p["design"]["trial_accounting"]["conservative_trials"], 126)

    def test_cycle2_exploratory_failure(self) -> None:
        self.assertFalse(self.c2["summary"]["primary_pass"])
        self.assertFalse(self.c2["summary"]["secondary_pass"])
        self.assertTrue(self.c2["summary"]["exploratory_same_sample"])
        self.assertAlmostEqual(self.c2["summary"]["primary_annual_diff_pp"], -0.79, places=2)
        self.assertAlmostEqual(self.c2["summary"]["secondary_annual_diff_pp"], -2.23, places=2)
        self.assertAlmostEqual(self.c2["comparisons"]["C10_balanced"]["annual_diff_pp"], 0.34, places=2)
        self.assertAlmostEqual(self.c2["comparisons"]["C10_balanced"]["monthly_diff_t"], 0.209, places=3)
        self.assertEqual(self.c2["design"]["trial_accounting"]["conservative_trials"], 130)
        res = pd.read_csv(ROOT / "reports" / "quality_cycle2_portfolio_results.csv")
        self.assertEqual(len(res), 6)
        new = res[res["strategy"].str.startswith(("A10_", "C10_"))]
        self.assertTrue((new["dsr_4"] == 0).all() and (new["dsr_130"] == 0).all())

    def test_evaluation_registry_pages_and_docs(self) -> None:
        self.assertEqual(self.es["summary"]["quality_v2_ratings"], {"A": 0, "B": 0, "C": 0, "D": 6})
        self.assertEqual(self.es["summary"]["quality_v2_F_quality_rating"], "D")
        self.assertFalse(self.es["summary"]["quality_v2_primary_pass"])
        self.assertAlmostEqual(self.es["summary"]["quality_v2_Q10_high_diff_pp"], -2.71, places=2)
        self.assertAlmostEqual(self.es["summary"]["quality_v2_A10_high_diff_pp"], -0.79, places=2)
        self.assertIn("quality_enhancement_layer", self.es["rubric"])
        self.assertEqual(self.es["quality_v2"]["summary"]["rating_counts"], {"A": 0, "B": 0, "C": 0, "D": 6})
        self.assertEqual(self.es["summary"]["factor_ratings"], {"S": 0, "A": 27, "B": 550, "C": 57, "D": 57})
        self.assertEqual(self.es["summary"]["strategy_ratings"], {"A": 0, "B": 2, "B0": 4, "C": 44, "D": 0})
        self.assertEqual(self.reg["quality_v2"]["factor_count"], 6)
        self.assertTrue(self.reg["quality_v2"]["separate_from_691_and_923"])
        self.assertTrue(all(e["allowed_in_new_research"] is False for e in self.reg["quality_v2"]["factors"]))
        self.assertEqual(self.reg["factor_count"], 923)
        page = (ROOT / "reports" / "factors.html").read_text(encoding="utf-8")
        for text in ("质量因子强化 v1", "负结果", "Q10_high", "F_quality"):
            self.assertIn(text, page)
        home = (ROOT / "reports" / "index.html").read_text(encoding="utf-8")
        self.assertIn("质量因子强化 v1", home)
        report = (ROOT / "docs" / "质量因子强化_v1.md").read_text(encoding="utf-8")
        for text in ("全部 D", "D", "F_quality", "Q10_high", "−2.71pp", "A10_high", "−0.79pp", "没有增强", "不晋升"):
            self.assertIn(text, report)


if __name__ == "__main__":
    unittest.main()
