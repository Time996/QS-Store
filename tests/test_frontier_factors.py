from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.pipeline import frontier_factors as ff
from quantlab.papers import load as load_papers

ROOT = Path(__file__).resolve().parents[1]


class FrontierFactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "frontier_factor_study.json").read_text(encoding="utf-8"))
        cls.a = pd.read_csv(ROOT / "reports" / "frontier_factor_audit.csv")
        cls.ic = pd.read_csv(ROOT / "reports" / "frontier_factor_monthly_ic.csv")
        cls.p = json.loads((ROOT / "reports" / "frontier_portfolio_study.json").read_text(encoding="utf-8"))
        cls.res = pd.read_csv(ROOT / "reports" / "frontier_portfolio_results.csv")
        cls.picks = pd.read_csv(ROOT / "reports" / "frontier_portfolio_picks.csv")
        cls.trades = pd.read_csv(ROOT / "reports" / "frontier_portfolio_trades.csv")
        cls.es = json.loads((ROOT / "reports" / "evaluation_standard_v1.json").read_text(encoding="utf-8"))
        cls.reg = json.loads((ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
        cls.wl = json.loads((ROOT / "data_lake" / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))
        cls.factors = {r["factor"]: r for r in cls.d["factor_scorecard"]}

    def test_meta_and_no_promotion(self) -> None:
        self.assertEqual(len(ff.FACTOR_NAMES), 17)
        self.assertEqual(len(set(ff.FACTOR_NAMES)), 17)
        self.assertEqual(len(ff.NONZERO_NAMES), 13)
        self.assertEqual(len(ff.ZERO_NAMES), 4)
        self.assertEqual(self.d["n_factors"], 17)
        self.assertEqual(self.a["factor"].tolist(), ff.FACTOR_NAMES)
        self.assertEqual(self.d["summary"]["rating_counts"], {"A": 0, "B": 2, "C": 4, "D": 11})
        self.assertEqual(self.d["summary"]["A_factors"], [])
        self.assertEqual(self.d["summary"]["B_factors"], ["F_intraday_ret_20", "F_ivol_market_20"])
        self.assertEqual(self.d["summary"]["f_passed"]["constructed"], False)
        self.assertFalse(self.d["summary"]["promotion_ready"])
        self.assertFalse(self.d["summary"]["G3_full"])
        self.assertEqual(self.d["summary"]["whitelist_active"], [])
        for r in self.d["factor_scorecard"]:
            self.assertEqual(r["gates"]["G0_study_level"], True)
            self.assertFalse(r["gates"]["G3_full"])
            self.assertFalse(r["promotion_ready"])
            self.assertEqual(r["gates"]["G1"], r["g1_pass"])
            self.assertEqual(r["gates"]["G2a"], r["g2a_pass"])
            self.assertEqual(r["gates"]["G2b"], r["g2b_pass"])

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
        self.assertEqual(int(g1.sum()), 6)
        self.assertEqual(int(g2a.sum()), 3)
        self.assertEqual(int(g2b.sum()), 1)
        self.assertEqual(a.loc[g2b, "factor"].tolist(), ["F_residual_momentum_12_1"])
        self.assertFalse(bool(a.loc[a["factor"] == "F_residual_momentum_12_1", "g1_pass"].iloc[0]))
        self.assertTrue(bool(a.loc[a["factor"] == "F_on_minus_id_20", "g1_pass"].iloc[0]))
        self.assertEqual(self.factors["F_on_minus_id_20"]["rating"], "C")
        self.assertEqual(self.factors["F_intraday_ret_20"]["rating"], "B")
        self.assertEqual(self.factors["F_ivol_market_20"]["rating"], "B")
        self.assertEqual(self.factors["F_iskew_market_60"]["rating"], "C")
        self.assertEqual(self.factors["F_return_skew_20"]["rating"], "C")

    def test_key_metrics_and_novelty(self) -> None:
        b = self.factors
        self.assertAlmostEqual(b["F_intraday_ret_20"]["mean_ic_full"], -0.071592, places=5)
        self.assertAlmostEqual(b["F_intraday_ret_20"]["t_full"], -4.607, places=2)
        self.assertAlmostEqual(b["F_intraday_ret_20"]["incremental_t"], -4.699, places=2)
        self.assertAlmostEqual(b["F_intraday_ret_20"]["incremental_ext_t"], -0.760, places=2)
        self.assertAlmostEqual(b["F_ivol_market_20"]["mean_ic_full"], -0.114854, places=5)
        self.assertAlmostEqual(b["F_ivol_market_20"]["t_full"], -6.758, places=2)
        self.assertAlmostEqual(b["F_residual_momentum_12_1"]["mean_ic_full"], -0.045799, places=5)
        self.assertAlmostEqual(b["F_residual_momentum_12_1"]["incremental_t"], 2.537, places=2)
        self.assertAlmostEqual(b["F_residual_momentum_12_1"]["incremental_ext_t"], 2.642, places=2)
        self.assertFalse(b["F_residual_momentum_12_1"]["novelty_pass"])
        self.assertFalse(b["F_ivol_market_20"]["novelty_pass"])
        self.assertEqual(b["F_ivol_market_20"]["max_factor_mean_abs_corr_691_name"], "vol_20")
        self.assertEqual(b["F_residual_momentum_12_1"]["max_factor_mean_abs_corr_691_name"], "mom_12_1")
        self.assertAlmostEqual(b["F_ivol_market_20"]["max_factor_mean_abs_corr_691"], 0.90001, places=4)
        self.assertAlmostEqual(b["F_residual_momentum_12_1"]["max_factor_mean_abs_corr_691"], 0.93267, places=4)
        self.assertEqual(self.d["summary"]["novelty_pass_count"], 15)
        self.assertEqual(self.d["summary"]["sign_confirmed_count"], 8)
        self.assertEqual(self.d["summary"]["g1_pass_count"], 6)
        self.assertEqual(self.d["summary"]["g2a_pass_count"], 3)
        self.assertEqual(self.d["summary"]["g2b_pass_count"], 1)
        self.assertEqual(self.d["summary"]["pairwise_pairs_ge_080"], 1)
        self.assertAlmostEqual(self.d["summary"]["pairwise_max_abs_corr"], 0.90785, places=4)

    def test_composite_and_f_passed(self) -> None:
        allr = self.d["f_all"]
        self.assertEqual(allr["names"], ff.NONZERO_NAMES)
        rec = allr["record"]
        self.assertEqual(rec["rating"], "C")
        self.assertAlmostEqual(rec["coverage_full"], 0.9977, places=4)
        self.assertAlmostEqual(rec["mean_ic_full"], 0.033894, places=5)
        self.assertAlmostEqual(rec["t_full"], 3.043, places=2)
        self.assertAlmostEqual(rec["incremental_ic_full"], 0.004257, places=5)
        self.assertAlmostEqual(rec["incremental_t"], 0.801, places=2)
        self.assertAlmostEqual(rec["incremental_ext_ic_full"], -0.003476, places=5)
        self.assertAlmostEqual(rec["incremental_ext_t"], -0.796, places=2)
        self.assertTrue(rec["novelty_pass"])
        self.assertAlmostEqual(rec["max_factor_mean_abs_corr_691"], 0.41143, places=4)
        self.assertEqual(self.d["f_passed"]["constructed"], False)
        self.assertEqual(self.d["f_passed"]["n_factors"], 0)
        self.assertEqual(self.d["summary"]["f_all"]["rating"], "C")
        self.assertEqual(len([r for r in self.ic.itertuples() if r.kind == "factor"]), 16 * 83 + 77)
        self.assertEqual(len([r for r in self.ic.itertuples() if r.kind == "composite"]), 83)

    def test_data_quality_and_controls(self) -> None:
        dq = self.d["data_quality"]
        self.assertEqual(dq["n_eligible_rows"], 351223)
        self.assertEqual(dq["n_months"], 83)
        self.assertEqual(dq["sample_start"], "2020-01-23")
        self.assertEqual(dq["sample_end"], "2026-11-30")
        self.assertGreaterEqual(dq["matched_any_factor_share"], 0.99)
        self.assertEqual(dq["residual_momentum_first_available"], "2019-08-30")
        self.assertEqual(dq["factor_count_unchanged"], 691)
        self.assertEqual(dq["strategy_count_unchanged"], 50)
        tr = dq["truncation"]
        self.assertTrue(tr["allclose_1e-8"])
        self.assertEqual(tr["cutoff"], "2023-06-30")
        self.assertGreater(tr["common_rows"], 100000)
        self.assertEqual(tr["only_full_rows"], 0)
        self.assertEqual(tr["only_truncated_rows"], 0)
        self.assertEqual(tr["nan_mismatch"], 0)
        self.assertLess(tr["max_abs_diff"], 1e-12)
        self.assertEqual(len(self.d["controls"]["top30"]), 30)
        self.assertEqual(len(self.d["controls"]["baseline"]), 33)
        self.assertEqual(len(self.d["controls"]["extended"]), 63)
        self.assertNotIn("CORR10", self.d["controls"]["baseline"])
        self.assertIn("CORR10", self.d["controls"]["extended"])
        self.assertIn("gap_open_20", self.d["controls"]["extended"])
        self.assertIn("OPEN0", self.d["controls"]["extended"])
        self.assertEqual(self.factors["F_high_volume_premium_20"]["coverage_full"], 0.9217)
        self.assertEqual(self.factors["F_residual_momentum_12_1"]["n_full"], 77)
        self.assertLess(self.factors["F_residual_momentum_12_1"]["coverage_early"], 0.80)
        for f in ("F_intraday_ret_20", "F_ivol_market_20", "F_lag_volume_beta_20", "F_iskew_market_60", "F_return_skew_20"):
            self.assertEqual(self.factors[f]["n_full"], 83)

    def test_portfolio_primary_and_sensitivity(self) -> None:
        p = self.p
        self.assertEqual(p["design"]["trial_accounting"]["new_trials"], 6)
        self.assertEqual(p["design"]["trial_accounting"]["conservative_trials"], 122)
        self.assertIn("frontier 6", p["design"]["trial_accounting"]["conservative_breakdown"])
        self.assertEqual(set(p["accounts"]), {"F10_high", "F10_balanced", "F20_high", "F20_balanced",
                                              "Fpure_high", "Fpure_balanced"})
        self.assertTrue(p["summary"]["primary_pass"])
        self.assertAlmostEqual(p["summary"]["primary_annual"], 0.2779, places=4)
        self.assertAlmostEqual(p["summary"]["primary_benchmark_annual"], 0.2514, places=4)
        self.assertAlmostEqual(p["summary"]["primary_annual_diff_pp"], 2.65, places=2)
        self.assertAlmostEqual(p["summary"]["primary_sharpe"], 1.53, places=2)
        self.assertAlmostEqual(p["summary"]["primary_benchmark_sharpe"], 1.37, places=2)
        self.assertAlmostEqual(p["summary"]["primary_monthly_diff_t"], 1.633, places=2)
        self.assertTrue(p["summary"]["secondary_pass"])
        self.assertAlmostEqual(p["summary"]["secondary_annual_diff_pp"], 1.47, places=2)
        self.assertEqual(p["summary"]["f_all_rating"], "C")
        self.assertFalse(p["summary"]["f_passed_available"])
        self.assertTrue(p["summary"]["no_promotion"])
        self.assertEqual(p["summary"]["p4_full"], 0)
        self.assertFalse(p["summary"]["in_50_strategy_scorecard"])
        self.assertEqual(p["summary"]["whitelist_active"], [])
        self.assertEqual(p["summary"]["pure_best"], "Fpure_high")
        self.assertAlmostEqual(p["summary"]["pure_best_annual"], -0.0163, places=4)
        for profile in ("high", "balanced"):
            w0 = p["v6_reconstruction_check_w0"][profile]
            self.assertTrue(w0["picks_same_all_48_months"])
            self.assertEqual(w0["max_weight_diff"], 0.0)
            self.assertEqual(w0["max_abs_net_diff"], 0.0)
            self.assertEqual(w0["abs_cagr_diff"], 0.0)
        comps = p["comparisons"]
        self.assertAlmostEqual(comps["F10_high"]["annual_diff_pp"], 2.65, places=2)
        self.assertAlmostEqual(comps["F10_balanced"]["annual_diff_pp"], 1.47, places=2)
        self.assertAlmostEqual(comps["F20_high"]["annual_diff_pp"], 1.49, places=2)
        self.assertAlmostEqual(comps["F20_balanced"]["annual_diff_pp"], 0.59, places=2)
        self.assertLess(comps["Fpure_high"]["annual_new"], 0.0)
        self.assertLess(comps["Fpure_balanced"]["annual_new"], 0.0)
        self.assertFalse(comps["Fpure_high"]["primary"])
        self.assertTrue(comps["F10_high"]["primary"])
        self.assertTrue(comps["F10_balanced"]["secondary"])
        self.assertEqual(p["v6_benchmark_check"]["high"]["ours_cagr"], 0.2514)
        self.assertEqual(p["v6_benchmark_check"]["balanced"]["ours_cagr"], 0.1904)
        self.assertEqual(p["v6_benchmark_check"]["high"]["abs_diff"], 0.0)

    def test_portfolio_accounts_picks_and_trades(self) -> None:
        p = self.p
        acct = p["accounts"]["F10_high"]
        self.assertAlmostEqual(acct["all"]["cagr"], 0.2779, places=4)
        self.assertAlmostEqual(acct["all"]["sharpe"], 1.53, places=2)
        self.assertAlmostEqual(acct["all"]["mdd"], -0.0639, places=4)
        self.assertAlmostEqual(acct["all"]["avg_turnover"], 0.874, places=3)
        self.assertAlmostEqual(acct["all"]["total_cost"], 0.0417, places=4)
        self.assertAlmostEqual(acct["cost_stress2_all"]["cagr"], 0.2646, places=4)
        self.assertAlmostEqual(acct["concentration"]["bank_avg_weight"], 0.5663, places=4)
        self.assertAlmostEqual(acct["concentration"]["financial_avg_weight"], 0.6682, places=4)
        self.assertEqual(acct["yearly"]["2023"], 0.214)
        self.assertEqual(acct["dsr"], {"n_trials_6": 0.0, "n_trials_122": 0.0})
        self.assertAlmostEqual(p["accounts"]["F10_balanced"]["cost_stress2_all"]["cagr"], 0.1912, places=4)
        self.assertAlmostEqual(p["accounts"]["Fpure_high"]["all"]["mdd"], -0.4990, places=4)
        self.assertEqual(p["diagnostics"]["picks_overlap_with_v6"]["F10_high"]["mean_overlap"], 25.5)
        self.assertEqual(p["diagnostics"]["picks_overlap_with_v6"]["F10_high"]["mean_names_changed"], 4.5)
        self.assertAlmostEqual(p["diagnostics"]["f_all_vs_v6_score_rank_corr"]["mean"], 0.2468, places=4)
        self.assertEqual(p["diagnostics"]["picks_overlap_with_v6"]["Fpure_high"]["mean_overlap"], 3.73)
        self.assertEqual(len(self.res), 8)
        self.assertEqual(set(self.res["strategy"]), {"v6_monthly_high", "v6_monthly_balanced",
                                                    "F10_high", "F10_balanced", "F20_high", "F20_balanced",
                                                    "Fpure_high", "Fpure_balanced"})
        self.assertEqual(len(self.picks), 6 * 48)
        self.assertEqual(len(self.trades), 8 * 48)
        self.assertEqual(set(self.picks["strategy"]), set(p["accounts"]))
        for row in self.picks.itertuples():
            w = json.loads(row.weights)
            self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
            self.assertEqual(len(row.picks.split("|")), int(row.n_picks))
            self.assertEqual(int(row.n_picks), 30)
        self.assertEqual(self.trades.groupby("strategy").size().to_dict(),
                         {k: 48 for k in self.res["strategy"]})

    def test_evaluation_standard_registry_and_pages(self) -> None:
        # Frozen legacy counts are unchanged.
        self.assertEqual(self.es["summary"]["factor_ratings"], {"S": 0, "A": 27, "B": 550, "C": 57, "D": 57})
        self.assertEqual(self.es["summary"]["strategy_ratings"], {"A": 0, "B": 2, "B0": 4, "C": 44, "D": 0})
        self.assertEqual(self.es["summary"]["minute_execution_verified_strategies"], 0)
        self.assertEqual(self.es["summary"]["minute_partial_evidence_strategies"], 42)
        self.assertEqual(self.es["summary"]["whitelist_active"], [])
        self.assertEqual(self.es["summary"]["frontier_factor_ratings"], {"A": 0, "B": 2, "C": 4, "D": 11})
        self.assertEqual(self.es["summary"]["frontier_factor_A_candidates"], [])
        self.assertEqual(self.es["summary"]["frontier_factor_f_all_rating"], "C")
        self.assertFalse(self.es["summary"]["frontier_factor_f_passed_constructed"])
        self.assertTrue(self.es["summary"]["frontier_portfolio_primary_pass"])
        self.assertAlmostEqual(self.es["summary"]["frontier_portfolio_primary_annual"], 0.2779, places=4)
        self.assertIn("frontier_layer", self.es["rubric"])
        self.assertEqual(self.es["frontier_factors"]["summary"]["rating_counts"], {"A": 0, "B": 2, "C": 4, "D": 11})
        self.assertEqual(len(self.es["frontier_factors"]["factor_scorecard"]), 17)
        self.assertEqual(len(self.es["frontier_portfolio"]["accounts"]), 6)
        self.assertIn("does not change historical conclusions", self.es["scope"])
        self.assertTrue(any("F10_high has no minute replay" in x or "F10_high has no minute replay" in x
                            for x in self.es["caveats"]))
        # Registry: frozen catalog count unchanged; frontier layer separate and never allowed.
        self.assertEqual(self.reg["factor_count"], 923)
        self.assertEqual(self.reg["frontier_factors"]["factor_count"], 17)
        self.assertTrue(self.reg["frontier_factors"]["separate_from_691_and_923"])
        self.assertTrue(all(e["allowed_in_new_research"] is False for e in self.reg["frontier_factors"]["factors"]))
        self.assertTrue(all(e["promotion_ready"] is False for e in self.reg["frontier_factors"]["factors"]))
        self.assertTrue(self.reg["evaluation_standard"]["frontier_portfolio_primary_pass"])
        self.assertEqual(self.wl["active"], [])
        factors_html = (ROOT / "reports" / "factors.html").read_text(encoding="utf-8")
        for text in ("前沿因子库升级 v1", "F_intraday_ret_20", "F_ivol_market_20", "F10_high", "纯 F_all"):
            self.assertIn(text, factors_html)
        self.assertNotIn("{{", factors_html)
        home_html = (ROOT / "reports" / "index.html").read_text(encoding="utf-8")
        self.assertIn("前沿因子库升级 v1", home_html)
        self.assertIn("27.79%", home_html)

    def test_papers_and_reports(self) -> None:
        papers = load_papers()
        self.assertGreaterEqual(len(papers), 85)
        urls = {p["url"] for p in papers}
        for doi in ("10.1016/j.jfineco.2019.03.011", "10.1016/j.jfineco.2020.06.006",
                    "10.1016/j.finmar.2020.100534", "10.1080/00036846.2023.2298658",
                    "10.1016/j.pacfin.2023.102219", "10.1016/j.jedc.2024.104997",
                    "10.1093/rfs/15.4.1005", "10.1093/jjfinec/nbi022"):
            self.assertIn(f"https://doi.org/{doi}", urls)
        pre = (ROOT / "docs" / "前沿因子库升级_预注册.md").read_text(encoding="utf-8")
        rep = (ROOT / "docs" / "前沿因子库升级_v1.md").read_text(encoding="utf-8")
        for text in ("17 个", "F_all", "G2b", "不晋升", "白名单"):
            self.assertIn(text, pre)
        for text in ("A 0、B 2、C 4、D 11", "F10_high", "27.79%", "25.14%", "1.63",
                     "纯 F_all", "没有分钟 P4", "白名单仍空", "不晋升"):
            self.assertIn(text, rep)
        for path in ("frontier_factor_audit.csv", "frontier_factor_monthly_ic.csv",
                     "frontier_factor_pairwise_corr.csv", "frontier_portfolio_results.csv",
                     "frontier_portfolio_picks.csv", "frontier_portfolio_trades.csv"):
            self.assertTrue((ROOT / "reports" / path).exists(), path)

    def test_formula_helpers(self) -> None:
        # OLS with intercept.
        x = np.linspace(-2, 2, 40)[:, None]
        y = 0.1 + 2.5 * x
        fit = ff._ols_stats(y, x, 30)
        self.assertAlmostEqual(float(fit["beta"][0]), 2.5, places=10)
        self.assertAlmostEqual(float(fit["alpha"][0]), 0.1, places=10)
        np.testing.assert_allclose(fit["resid"][:, 0], 0.0, atol=1e-12)
        # Sample skewness / excess kurtosis match pandas.
        rng = np.random.default_rng(20270102)
        r = rng.normal(0.0005, 0.02, size=(20, 1))
        s = pd.Series(r[:, 0])
        self.assertAlmostEqual(float(ff._sample_skew(r, 15)[0]), float(s.skew()), places=10)
        self.assertAlmostEqual(float(ff._sample_excess_kurt(r, 15)[0]), float(s.kurt()), places=10)
        # Masked minimum observations.
        z = np.array([[1.0], [np.nan], [3.0]])
        self.assertTrue(np.isnan(ff._masked_mean(z, 3)[0]))
        self.assertAlmostEqual(float(ff._masked_var(z, 2)[0]), 2.0, places=12)
        # Composite orientation, neutral missing value and min-column gate.
        df = pd.DataFrame({
            "date": ["2024-01-31"] * 5,
            "code": ["A", "B", "C", "D", "E"],
            "f1": [1.0, 2.0, 3.0, 4.0, 1.0],
            "f2": [1.0, 2.0, 3.0, 4.0, np.nan],
            "f3": [1.0, np.nan, 3.0, 4.0, np.nan],
        })
        comp = ff.build_composite(df, ["f1", "f2", "f3"], {"f1": 1, "f2": -1, "f3": 1}, 2)
        # Ties use average ranks: f1 ranks are .3/.6/.8/1/.3.
        self.assertAlmostEqual(float(comp.iloc[0]), (0.3 + 0.75 + 1.0 / 3.0) / 3.0, places=6)
        self.assertAlmostEqual(float(comp.iloc[1]), (0.6 + 0.5 + 0.5) / 3.0, places=6)
        self.assertAlmostEqual(float(comp.iloc[2]), (0.8 + 0.25 + 2.0 / 3.0) / 3.0, places=6)
        self.assertAlmostEqual(float(comp.iloc[3]), (1.0 + 0.0 + 1.0) / 3.0, places=6)
        self.assertTrue(np.isnan(comp.iloc[4]))


if __name__ == "__main__":
    unittest.main()
