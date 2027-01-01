from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from quantlab.pipeline import minute_focus_replay as mf

ROOT = Path(__file__).resolve().parents[1]


class MinuteFocusReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "minute_focus_study.json").read_text(encoding="utf-8"))
        cls.res = pd.read_csv(ROOT / "reports" / "minute_focus_results.csv")
        cls.compare = pd.read_csv(ROOT / "reports" / "minute_focus_compare.csv")
        cls.vs = pd.read_csv(ROOT / "reports" / "minute_focus_vs_v6.csv")
        cls.std = cls.res[cls.res["scenario"] == "standard"].set_index("model")
        cls.study_std = {x["model"]: x for x in cls.d["results"] if x["scenario"] == "standard"}

    def test_plans_targets_and_periods(self) -> None:
        plans = mf.load_plans()
        self.assertEqual(len(plans), 42)
        symbols = mf.target_symbols(plans)
        self.assertEqual(len(symbols), 451)
        self.assertEqual(len([k for k in plans if k.startswith("hybrid_")]), 6)
        self.assertEqual(len([k for k in plans if k.startswith("signal_")]), 8)
        self.assertEqual(len([k for k in plans if k.startswith("ml_")]), 24)
        self.assertEqual(len([k for k in plans if k.startswith("v6_")]), 4)
        for k, plan in plans.items():
            monthly = k.startswith(("hybrid_", "signal_")) or k.startswith("v6_monthly")
            self.assertEqual(len(plan), 47 if monthly else 16, k)
            self.assertEqual(max(plan), pd.Timestamp("2026-10-30") if monthly else pd.Timestamp("2026-09-30"), k)
            for w in plan.values():
                self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
                self.assertTrue((w > 0).all())

    def test_scope_coverage_and_boundaries(self) -> None:
        d = self.d
        self.assertEqual(d["schema"], "minute_focus_study_v1")
        cov = d["coverage"]
        self.assertEqual(cov["symbols"], 451)
        self.assertEqual(cov["dates"], 990)
        self.assertEqual(cov["first"], "2022-11-01")
        self.assertEqual(cov["last"], "2026-11-30")
        self.assertEqual(cov["shards"], 174)
        self.assertEqual(cov["history_shards"], 166)
        self.assertEqual(cov["recent_shards"], 8)
        self.assertEqual(cov["duplicate_rows_overwritten"], 0)
        self.assertGreater(cov["minute_rows_valid"], 5_000_000)
        self.assertEqual(cov["stock_days_p610"], 445078)
        self.assertEqual(d["scope"]["monthly_periods"], 47)
        self.assertEqual(d["scope"]["quarterly_complete_periods"], 15)
        self.assertEqual(d["scope"]["ledger_end"], "2026-11-30")
        self.assertIn("not full 16 quarters/48 months", " ".join(d["caveats"]).lower())

    def test_v6_reconciliation_against_codex(self) -> None:
        val = self.d["validation"]["v6_reconciliation"]
        self.assertEqual(set(val), {"v6_quarterly_high", "v6_quarterly_balanced"})
        for key, ref_annual in (("v6_quarterly_high", 0.271912), ("v6_quarterly_balanced", 0.25252)):
            v = val[key]
            self.assertAlmostEqual(v["codex_branch"]["annual"], ref_annual, places=6)
            self.assertLess(abs(v["delta"]["annual"]), 0.001)
            self.assertLess(abs(v["delta"]["sharpe"]), 0.01)
            self.assertLess(abs(v["delta"]["drawdown"]), 0.002)
        self.assertAlmostEqual(self.std.loc["v6_quarterly_high", "annual"], 0.271644, places=5)
        self.assertAlmostEqual(self.std.loc["v6_quarterly_high", "sharpe"], 1.560637, places=4)
        self.assertAlmostEqual(self.std.loc["v6_quarterly_high", "drawdown"], -0.107332, places=4)
        self.assertAlmostEqual(self.std.loc["v6_quarterly_balanced", "annual"], 0.252318, places=5)
        # 15-quarter close-vs-minute gap reproduces Codex's roughly +8.27pp.
        c = self.compare.set_index("model")
        self.assertAlmostEqual(c.loc["v6_quarterly_high", "diff_pp"], 8.27, places=1)
        self.assertAlmostEqual(c.loc["v6_quarterly_balanced", "diff_pp"], 8.31, places=1)

    def test_42_standard_and_78_total_accounts(self) -> None:
        self.assertEqual(len(self.std), 42)
        self.assertEqual(len(self.res), 78)
        self.assertEqual(int((self.res["scenario"] == "standard").sum()), 42)
        self.assertEqual(int((self.res["scenario"] == "double").sum()), 18)
        self.assertEqual(int((self.res["scenario"] == "thin").sum()), 18)
        self.assertEqual(len(self.compare), 42)
        self.assertEqual(len(self.vs), 38)
        self.assertTrue((self.std["complete"] > 0.95).all())
        self.assertTrue((self.std["exposure"] > 0.85).all())
        self.assertTrue((self.std["fees"] > 0).all())
        self.assertTrue((self.std["min_cash"] >= 0).all())
        self.assertLessEqual(float(self.std["peak_participation"].max()), 0.05 + 1e-9)
        self.assertAlmostEqual(float(self.std.loc["v6_monthly_high", "complete"]), 0.978512, places=5)
        self.assertEqual(int(self.std["parents"].sum()), 55628)
        self.assertEqual(int(self.std["fills"].sum()), 61385)
        self.assertEqual(int(self.std["blocked_buy"].sum()), 30)
        self.assertEqual(int(self.std["blocked_sell"].sum()), 130)
        self.assertEqual(int(self.std["partial"].sum()), 93)
        self.assertEqual(int(self.std["pending_days"].sum()), 128)

    def test_key_minute_rankings_and_h1_still_fails(self) -> None:
        s = self.std
        self.assertAlmostEqual(s.loc["hybrid_H10_high", "annual"], 0.283520, places=5)
        self.assertAlmostEqual(s.loc["hybrid_H10_balanced", "annual"], 0.225018, places=5)
        self.assertAlmostEqual(s.loc["hybrid_H20_high", "annual"], 0.245475, places=5)
        self.assertAlmostEqual(s.loc["hybrid_H20_balanced", "annual"], 0.224053, places=5)
        self.assertAlmostEqual(s.loc["v6_monthly_high", "annual"], 0.289520, places=5)
        self.assertAlmostEqual(s.loc["v6_monthly_balanced", "annual"], 0.213284, places=5)
        vs = self.vs.set_index("model")
        self.assertAlmostEqual(vs.loc["hybrid_H20_high", "annual_diff_pp"], -4.40, places=2)
        self.assertAlmostEqual(vs.loc["hybrid_H20_balanced", "annual_diff_pp"], 1.08, places=2)
        self.assertAlmostEqual(vs.loc["hybrid_H10_high", "annual_diff_pp"], -0.60, places=2)
        self.assertAlmostEqual(vs.loc["hybrid_H10_balanced", "annual_diff_pp"], 1.17, places=2)
        self.assertLess(vs.loc["hybrid_H30_high", "annual_diff_pp"], 0.0)
        self.assertLess(vs.loc["hybrid_H30_balanced", "annual_diff_pp"], 0.0)
        ml = self.vs[self.vs["frequency"] == "quarterly"]
        self.assertTrue((ml["annual_diff_pp"] < 0).all())
        signal = self.vs[self.vs["model"].str.startswith("signal_")]
        self.assertTrue((signal["annual_diff_pp"] < 0).all())
        self.assertAlmostEqual(self.std.loc["ml_v2_fusion_high", "annual"], 0.181570, places=5)
        self.assertAlmostEqual(self.std.loc["signal_E2_family_res_high", "annual"], 0.081797, places=5)
        # H20 high is the pre-registered primary; it still does not beat same-frequency v6.
        self.assertLess(self.std.loc["hybrid_H20_high", "annual"], self.std.loc["v6_monthly_high", "annual"])

    def test_minute_vs_close_same_window(self) -> None:
        c = self.compare.copy()
        c["ann_diff_pp"] = (c["minute_calendar_annual"] - c["close_calendar_annual"]) * 100
        monthly = c[c["window"].str.startswith("47")]
        quarterly = c[c["window"].str.startswith("15")]
        self.assertEqual(len(monthly), 16)
        self.assertEqual(len(quarterly), 26)
        self.assertGreater(float(monthly["ann_diff_pp"].min()), 0.9)
        self.assertLess(float(monthly["ann_diff_pp"].max()), 4.3)
        self.assertGreater(float(quarterly["ann_diff_pp"].min()), -4.4)
        self.assertLess(float(quarterly["ann_diff_pp"].max()), 1.4)
        self.assertAlmostEqual(float(quarterly.loc[quarterly["model"] == "ml_v3_gbdt_balanced", "diff_pp"].iloc[0]), -24.86, places=1)
        self.assertAlmostEqual(float(quarterly.loc[quarterly["model"] == "ml_v3_fusion_high", "diff_pp"].iloc[0]), 3.14, places=1)

    def test_stress_all_positive_and_order_holds(self) -> None:
        stress = self.res[self.res["scenario"] != "standard"]
        self.assertEqual(len(stress), 36)
        self.assertTrue((stress["annual"] > 0).all())
        self.assertGreater(float(stress["annual"].min()), 0.06)
        for model, expected in (("hybrid_H20_high", (0.2275, 0.2432)),
                                ("hybrid_H20_balanced", (0.2060, 0.2215)),
                                ("hybrid_H10_high", (0.2668, 0.2809)),
                                ("v6_monthly_high", (0.2759, 0.2858)),
                                ("v6_quarterly_high", (0.2659, 0.2661))):
            x = self.res[self.res["model"] == model].set_index("scenario")
            self.assertAlmostEqual(float(x.loc["double", "annual"]), expected[0], places=3)
            self.assertAlmostEqual(float(x.loc["thin", "annual"]), expected[1], places=3)
        h20_stress = self.res[(self.res["model"] == "hybrid_H20_high") & (self.res["scenario"] != "standard")]
        v6_stress = self.res[(self.res["model"] == "v6_monthly_high") & (self.res["scenario"] != "standard")]
        self.assertTrue((h20_stress["annual"].to_numpy() < v6_stress["annual"].to_numpy()).all())

    def test_evaluation_standard_uses_partial_minute_evidence_only(self) -> None:
        es = json.loads((ROOT / "reports" / "evaluation_standard_v1.json").read_text(encoding="utf-8"))
        ss = es["strategy_scorecard"]["summary"]
        self.assertEqual(ss["minute_partial_evidence"], 42)
        self.assertEqual(ss["minute_execution_verified"], 0)
        self.assertEqual(ss["p4_pass"], 0)
        self.assertEqual(ss["minute_evidence_status_counts"],
                         {"none": 8, "partial": 42, "partial_external_branch": 0, "verified": 0})
        self.assertEqual(es["summary"]["promotion_ready_strategies"], 0)
        self.assertEqual(es["summary"]["minute_focus_covered_strategies"], 42)
        rows = {r["key"]: r for r in es["strategy_scorecard"]["unified_table"]}
        self.assertEqual(rows["hybrid_H20_high"]["rating"], "C")
        self.assertEqual(rows["hybrid_H20_high"]["minute_evidence_status"], "partial")
        self.assertFalse(rows["hybrid_H20_high"]["minute_execution_verified"])
        self.assertFalse(rows["hybrid_H20_high"]["gates"]["P4_minute_execution"])
        self.assertEqual(rows["signal_quarterly_E2_family_res_high"]["minute_evidence_status"], "none")
        self.assertEqual(rows["v6_quarterly_high"]["minute_evidence"]["source"], "focused_replay")
        self.assertIn("v6_reconciliation", rows["v6_quarterly_high"]["minute_evidence"])

    def test_report_registry_and_whitelist(self) -> None:
        report = (ROOT / "docs" / "分钟级执行回放_扩展.md").read_text(encoding="utf-8")
        for text in ("27.16%", "24.55%", "28.95%", "47/48", "15 完整季", "P4 完整通过仍为", "0/50", "没有晋升"):
            self.assertIn(text, report)
        reg = json.loads((ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
        es = reg["evaluation_standard"]
        self.assertEqual(es["minute_partial_evidence_strategies"], 42)
        self.assertEqual(es["minute_focus"]["coverage"]["symbols"], 451)
        self.assertEqual(es["minute_focus"]["coverage"]["shards"], 174)
        self.assertAlmostEqual(es["minute_focus"]["v6_validation"]["v6_quarterly_high"]["focused_replay"]["annual"], 0.271644, places=5)
        self.assertEqual(sum(1 for e in reg["factors"] if e.get("allowed_in_new_research")), 0)
        self.assertEqual(json.loads((ROOT / "data_lake" / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))["active"], [])


if __name__ == "__main__":
    unittest.main()
