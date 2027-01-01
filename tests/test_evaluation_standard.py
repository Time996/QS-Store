from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.pipeline import evaluation_standard as es

ROOT = Path(__file__).resolve().parents[1]


class EvaluationStandardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "evaluation_standard_v1.json").read_text(encoding="utf-8"))
        cls.factors = pd.read_csv(ROOT / "reports" / "all_factor_audit_repair_ic.csv")
        cls.strategies = pd.read_csv(ROOT / "reports" / "evaluation_standard_v1_strategies.csv")
        cls.registry = json.loads((ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
        cls.whitelist = json.loads((ROOT / "data_lake" / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))

    def test_rubric_thresholds_and_addendum(self) -> None:
        r = self.d["rubric"]
        self.assertEqual(r["version"], "evaluation_standard_v1")
        g1 = r["factor"]["G1_statistics"]
        self.assertEqual(g1["coverage_full_min"], 0.80)
        self.assertEqual(g1["abs_mean_ic_min"], 0.01)
        self.assertEqual(g1["abs_t_min"], 2.0)
        self.assertEqual(g1["bh_q_max"], 0.10)
        self.assertEqual(g1["block_p_max"], 0.10)
        self.assertEqual(g1["sign_consistent_positive_month_rate_min"], 0.55)
        self.assertTrue(g1["early_late_same_sign"])
        g2 = r["factor"]["G2_independence"]
        self.assertEqual(g2["incremental_ic_gt"], 0.0)
        self.assertEqual(g2["incremental_t_min"], 2.0)
        self.assertEqual(g2["mean_abs_corr_existing32_max"], 0.85)
        p2 = r["strategy"]["P2_success_and_risk"]
        self.assertEqual(p2["win_rate_min"], 0.55)
        self.assertEqual(p2["profit_factor_min"], 1.5)
        self.assertEqual(p2["payoff_ratio_min"], 1.5)
        self.assertEqual(p2["path_mdd_max_abs"], 0.20)
        self.assertIn("P4_minute_execution_addendum", r["strategy"])
        self.assertIn("minute", json.dumps(r, ensure_ascii=False).lower())

    def test_factor_gate_recomputation_matches_summary(self) -> None:
        a = self.factors.copy()
        same = (a["mean_ic_early"] * a["mean_ic_late"]) > 0
        scr = np.where(a["mean_ic_full"] >= 0, a["positive_rate_full"], 1.0 - a["positive_rate_full"])
        g1 = (
            (a["coverage_full"] >= 0.80)
            & (a["mean_ic_full"].abs() >= 0.01)
            & (a["t_full"].abs() >= 2.0)
            & (a["q_full"] <= 0.10)
            & (a["block_p_full"] <= 0.10)
            & (scr >= 0.55)
            & same
        )
        g2 = (
            (a["incremental_ic_full"] > 0.0)
            & (a["incremental_t"] >= 2.0)
            & (a["mean_abs_corr_existing32"] <= 0.85)
        )
        g3p = (a["n_full"] >= 60) & same
        summary = self.d["factor_scorecard"]["summary"]
        self.assertEqual(summary["n_factors"], 691)
        self.assertEqual(summary["g1_pass"], int(g1.sum()))
        self.assertEqual(summary["g2_pass"], int(g2.sum()))
        self.assertEqual(summary["g1_and_g2_pass"], int((g1 & g2).sum()))
        self.assertEqual(summary["g3_partial_pass"], int(g3p.sum()))
        some = (
            (a["coverage_full"] >= 0.80)
            & (a["mean_ic_full"].abs() >= 0.01)
            & (
                (a["t_full"].abs() >= 2.0)
                | (a["q_full"] <= 0.10)
                | (a["block_p_full"] <= 0.10)
                | (scr >= 0.55)
            )
        )
        self.assertEqual(summary["ratings"]["A"], int((g1 & g2).sum()))
        self.assertEqual(summary["ratings"]["B"], int((g1 & ~g2).sum()))
        self.assertEqual(summary["ratings"]["C"], int((~g1 & some).sum()))
        self.assertEqual(summary["ratings"]["D"], int((~g1 & ~some).sum()))
        self.assertEqual(summary["ratings"]["S"], 0)
        self.assertEqual(summary["promotion_ready"], 0)
        self.assertEqual(summary["a_candidates"], int((g1 & g2).sum()))
        self.assertEqual(len(self.d["factor_scorecard"]["factors"]), 691)
        self.assertEqual(len(self.d["factor_scorecard"]["a_candidates"]), int((g1 & g2).sum()))

    def test_factor_a_candidates_not_promotion_and_duplicates_disclosed(self) -> None:
        fs = self.d["factor_scorecard"]
        self.assertEqual(fs["g0_study_level"]["pass"], True)
        self.assertEqual(fs["g0_study_level"]["strict_return_policy"]["applied_to_these_results"], False)
        self.assertEqual(fs["summary"]["g3_full_pass"], 0)
        names = {x["factor"] for x in fs["a_candidates"]}
        self.assertIn("gap_open_20", names)
        self.assertIn("Alpha15", names)
        self.assertIn("PV_open_gap_1", names)
        self.assertTrue(fs["summary"]["promotion_ready"] == 0)
        self.assertTrue(all(x["promotion_ready"] is False for x in fs["factors"] if x["rating"] == "A"))
        self.assertTrue(all(x["gates"]["G1"] and x["gates"]["G2"] for x in fs["factors"] if x["rating"] == "A"))
        self.assertIn(["Alpha15", "PV_open_gap_1"], fs["summary"]["a_exact_duplicate_groups"])
        self.assertIn(["SUMP60", "SUMD60"], fs["summary"]["a_exact_duplicate_groups"])
        # High |IC| but no independent increment -> B, not A.
        by_name = {x["factor"]: x for x in fs["factors"]}
        self.assertEqual(by_name["amount_20"]["rating"], "B")
        self.assertLess(abs(by_name["amount_20"]["metrics"]["incremental_ic_full"]), 0.001)
        self.assertEqual(by_name["gap_open_20"]["rating"], "A")

    def test_strategy_summary_no_a_no_promotion_and_minute_gate(self) -> None:
        ss = self.d["strategy_scorecard"]["summary"]
        self.assertEqual(ss["n_strategies"], 50)
        self.assertEqual(ss["rating_counts"], {"A": 0, "B": 2, "B0": 4, "C": 44, "D": 0})
        self.assertEqual(ss["promotion_ready"], 0)
        self.assertEqual(ss["minute_execution_verified"], 0)
        self.assertEqual(ss["p1_pass"], 6)
        self.assertEqual(ss["p2_pass"], 21)
        self.assertEqual(ss["p3_pass"], 0)
        self.assertEqual(ss["p4_pass"], 0)
        rows = self.d["strategy_scorecard"]["unified_table"]
        self.assertEqual(len(rows), 50)
        self.assertTrue(all(r["promotion_ready"] is False for r in rows))
        self.assertTrue(all(r["minute_execution_verified"] is False for r in rows))
        self.assertTrue(all(r["gates"]["P4_minute_execution"] is False for r in rows))
        b = sorted(r["key"] for r in rows if r["rating"] == "B")
        self.assertEqual(b, ["hybrid_H10_balanced", "hybrid_H20_balanced"])
        b0 = sorted(r["key"] for r in rows if r["rating"] == "B0")
        self.assertEqual(b0, ["v6_monthly_balanced", "v6_monthly_high", "v6_quarterly_balanced", "v6_quarterly_high"])
        h20 = next(r for r in rows if r["key"] == "hybrid_H20_high")
        self.assertEqual(h20["rating"], "C")
        self.assertFalse(h20["gates"]["P1"])
        self.assertTrue(h20["gates"]["P2"])
        self.assertIn("P4: minute execution/capacity verification", h20["missing_for_promotion"][-1])

    def test_unified_csv_matches_json(self) -> None:
        self.assertEqual(len(self.strategies), 50)
        self.assertEqual(set(self.strategies["key"]), {r["key"] for r in self.d["strategy_scorecard"]["unified_table"]})
        rows = {r["key"]: r for r in self.d["strategy_scorecard"]["unified_table"]}
        for row in self.strategies.itertuples():
            r = rows[row.key]
            self.assertEqual(row.rating, r["rating"])
            self.assertAlmostEqual(row.net_cagr, r["net_cagr"], places=6)
            self.assertAlmostEqual(row.win_rate, r["win_rate"], places=6)
            self.assertEqual(row.P4_minute_execution, r["gates"]["P4_minute_execution"])
        self.assertEqual(set(self.d["strategy_scorecard"]["flat_columns"]), set(self.strategies.columns))

    def test_whitelist_empty_and_registry_references_only(self) -> None:
        self.assertEqual(self.whitelist["active"], [])
        self.assertEqual(sum(1 for e in self.registry["factors"] if e.get("allowed_in_new_research")), 0)
        for key in ("signal_enhance_monthly", "hybrid_enhance", "evaluation_standard", "data_repair", "signal_enhance"):
            self.assertIn(key, self.registry)
        self.assertEqual(self.registry["evaluation_standard"]["promotion_ready_strategies"], 0)
        self.assertEqual(self.registry["evaluation_standard"]["minute_execution_verified_strategies"], 0)
        self.assertEqual(self.registry["evaluation_standard"]["whitelist_active"], [])

    def test_standard_does_not_rerun_or_mutate_history(self) -> None:
        # The standard reads published outputs only; scores must remain consistent with source summaries.
        v6 = json.loads((ROOT / "reports" / "fullA_repair_v6.json").read_text(encoding="utf-8"))
        rows = {r["key"]: r for r in self.d["strategy_scorecard"]["unified_table"]}
        self.assertAlmostEqual(rows["v6_quarterly_high"]["net_cagr"], v6["variants"]["quarterly_high"]["all"]["cagr"], places=5)
        self.assertAlmostEqual(rows["v6_monthly_high"]["net_cagr"], v6["variants"]["monthly_high"]["all"]["cagr"], places=5)
        self.assertIn("does not change historical conclusions", self.d["scope"])
        self.assertEqual(self.d["summary"]["whitelist_active"], [])


if __name__ == "__main__":
    unittest.main()
