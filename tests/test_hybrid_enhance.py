from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from quantlab.pipeline import hybrid_enhance as he
from quantlab.pipeline import signal_enhance_monthly as sem

ROOT = Path(__file__).resolve().parents[1]


class HybridEnhanceOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "hybrid_enhance_study.json").read_text(encoding="utf-8"))
        cls.trades = pd.read_csv(ROOT / "reports" / "hybrid_enhance_trades.csv")
        cls.picks = pd.read_csv(ROOT / "reports" / "hybrid_enhance_picks.csv")
        cls.monthly = json.loads((ROOT / "reports" / "signal_enhance_monthly_study.json").read_text(encoding="utf-8"))

    def test_schema_design_and_strategy_set(self) -> None:
        d = self.d
        self.assertEqual(d["schema"], "hybrid_enhance_study_v1")
        self.assertEqual(d["design"]["weights"], [0.1, 0.2, 0.3])
        self.assertEqual(d["design"]["primary_weight"], 0.2)
        self.assertEqual(d["design"]["trial_counts"], {"new_hybrid": 6, "conservative": 116})
        self.assertEqual(d["data"]["rebalance"], "monthly")
        self.assertEqual(d["data"]["periods"], 48)
        self.assertEqual(d["data"]["signal_period"], ["2022-12-30", "2026-11-30"])
        expected = {"v6_high", "v6_balanced"}
        for w in ("H10", "H20", "H30"):
            expected |= {f"{w}_high", f"{w}_balanced"}
        self.assertEqual(set(d["strategies"]), expected)
        self.assertEqual(set(self.trades["strategy"].unique()), expected)
        self.assertEqual(len(self.picks), 6 * 48)
        self.assertEqual(set(self.picks["strategy"]), expected - {"v6_high", "v6_balanced"})

    def test_weight_zero_reproduces_v6_picks_weights_and_cagr(self) -> None:
        d = self.d
        for profile, cagr in (("high", 0.2514), ("balanced", 0.1904)):
            z = d["v6_reconstruction_check_w0"][profile]
            self.assertTrue(z["picks_same_all_48_months"])
            self.assertEqual(z["max_weight_diff"], 0.0)
            self.assertAlmostEqual(z["zero_weight_cagr"], cagr, places=4)
            self.assertAlmostEqual(z["published_repaired_v6_cagr"], cagr, places=4)
            b = d["v6_benchmark_check"][profile]
            self.assertLess(b["abs_diff"], 1e-9)
            self.assertAlmostEqual(b["ours_cagr"], cagr, places=4)
            self.assertAlmostEqual(b["repaired_v6_monthly_cagr"], cagr, places=4)

    def test_dsr_6_and_116_and_all_zero(self) -> None:
        for key, s in self.d["strategies"].items():
            self.assertEqual(set(s["dsr"]), {"n_trials_6", "n_trials_116"}, key)
            self.assertEqual(s["dsr"]["n_trials_6"], 0.0, key)
            self.assertEqual(s["dsr"]["n_trials_116"], 0.0, key)

    def test_h20_primary_result_and_h1_not_confirmed(self) -> None:
        d = self.d
        h = d["strategies"]
        self.assertAlmostEqual(h["v6_high"]["all"]["cagr"], 0.2514, places=4)
        self.assertAlmostEqual(h["v6_balanced"]["all"]["cagr"], 0.1904, places=4)
        self.assertAlmostEqual(h["H20_high"]["all"]["cagr"], 0.2230, places=3)
        self.assertAlmostEqual(h["H20_balanced"]["all"]["cagr"], 0.2012, places=3)
        self.assertAlmostEqual(h["H10_high"]["all"]["cagr"], 0.2512, places=3)
        self.assertAlmostEqual(h["H10_balanced"]["all"]["cagr"], 0.2016, places=3)
        self.assertAlmostEqual(h["H30_high"]["all"]["cagr"], 0.2168, places=3)
        self.assertAlmostEqual(h["H30_balanced"]["all"]["cagr"], 0.1827, places=3)
        p = d["primary_comparison"]
        self.assertFalse(p["H20_beats_v6_high"])
        self.assertTrue(p["H20_beats_v6_balanced"])
        self.assertAlmostEqual(p["H20_high_cagr"], 0.2230, places=3)
        self.assertAlmostEqual(p["H20_balanced_cagr"], 0.2012, places=3)
        self.assertLess(p["H20_high_vs_v6_high"]["hybrid_minus_v6_cagr_pp"], 0.0)
        self.assertGreater(p["H20_balanced_vs_v6_balanced"]["hybrid_minus_v6_cagr_pp"], 0.0)
        # H1 is not satisfied by the pre-registered primary H20 high profile.
        self.assertLess(h["H20_high"]["all"]["sharpe"], h["v6_high"]["all"]["sharpe"])
        self.assertGreater(h["H20_high"]["cost_stress2_all"]["cagr"], 0.0)

    def test_win_stats_and_success_endpoints_from_trades(self) -> None:
        for key in ("H10_high", "H20_high", "H30_high"):
            ref = sem.win_stats(self.trades[self.trades["strategy"].eq(key)], ppy=12)
            got = self.d["strategies"][key]["win_stats"]
            for field in ("win_rate", "profit_factor", "payoff_ratio", "median_net", "min_net", "n"):
                self.assertEqual(got[field], ref[field], (key, field))
        h20 = self.d["strategies"]["H20_high"]
        self.assertAlmostEqual(h20["win_stats"]["win_rate"], 0.6667, places=3)
        self.assertAlmostEqual(h20["win_stats"]["profit_factor"], 3.313, places=2)
        self.assertAlmostEqual(h20["win_stats"]["payoff_ratio"], 1.656, places=2)
        self.assertAlmostEqual(h20["mdd_monthly_path"], -0.1024, places=3)
        self.assertAlmostEqual(h20["all"]["total_cost"], 0.0547, places=3)
        self.assertLess(h20["win_stats"]["win_rate"], 0.75)
        self.assertLess(h20["win_stats"]["payoff_ratio"], self.d["strategies"]["v6_high"]["win_stats"]["payoff_ratio"])

    def test_hybrid_reduces_bank_concentration_but_keeps_anchor(self) -> None:
        v6 = self.d["strategies"]["v6_high"]["concentration"]
        h20 = self.d["strategies"]["H20_high"]["concentration"]
        self.assertLess(h20["bank_avg_weight"], v6["bank_avg_weight"])
        self.assertGreater(h20["bank_avg_weight"], 0.4)
        self.assertGreater(h20["financial_avg_weight"], 0.5)

    def test_monthly_context_is_recorded(self) -> None:
        ctx = self.d["monthly_signal_context"]
        for key in ("v6_high", "E2_family_res_high", "E2_family_res_balanced"):
            self.assertIn(key, ctx)
        self.assertAlmostEqual(ctx["E2_family_res_high"]["cagr"], 0.0567, places=3)
        self.assertAlmostEqual(ctx["v6_high"]["cagr"], 0.2514, places=3)
        self.assertIn("no quarterly rebalancing", " ".join(self.d["caveats"]))

    def test_primary_weight_constant(self) -> None:
        self.assertEqual(he.PRIMARY_WEIGHT, 0.20)
        self.assertEqual(he.WEIGHTS, [0.10, 0.20, 0.30])
        self.assertEqual(he.DSR_TRIALS, 116)


if __name__ == "__main__":
    unittest.main()
