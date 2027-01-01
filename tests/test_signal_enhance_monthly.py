from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from quantlab.pipeline import signal_enhance_monthly as sem

ROOT = Path(__file__).resolve().parents[1]


class MonthlySignalOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = json.loads((ROOT / "reports" / "signal_enhance_monthly_study.json").read_text(encoding="utf-8"))
        cls.trades = pd.read_csv(ROOT / "reports" / "signal_enhance_monthly_trades.csv")
        cls.picks = pd.read_csv(ROOT / "reports" / "signal_enhance_monthly_picks.csv")

    def test_schema_scope_and_strategy_set(self) -> None:
        d = self.d
        self.assertEqual(d["schema"], "signal_enhance_monthly_study_v1")
        self.assertEqual(d["data"]["rebalance"], "monthly")
        self.assertEqual(d["data"]["hold_months"], 1)
        self.assertEqual(d["data"]["signal_dates"], 48)
        expected = {"v6_high", "v6_balanced"}
        for variant in ("B0_raw", "B0_res", "E1_family", "E2_family_res"):
            expected |= {f"{variant}_high", f"{variant}_balanced"}
        self.assertEqual(set(d["strategies"]), expected)
        self.assertEqual(set(self.trades["strategy"].unique()), expected)
        self.assertEqual(len(self.picks), 8 * 48)

    def test_only_frequency_changed_and_v6_zero_diff(self) -> None:
        d = self.d
        self.assertIn("only rebalance frequency", d["design"]["change"])
        for profile, expected in (("high", 0.2514), ("balanced", 0.1904)):
            c = d["v6_benchmark_check"][profile]
            self.assertLess(c["abs_diff"], 1e-9)
            self.assertAlmostEqual(c["repaired_v6_monthly_cagr"], expected, places=4)
            self.assertAlmostEqual(c["ours_cagr"], expected, places=4)
        self.assertAlmostEqual(d["strategies"]["v6_high"]["all"]["cagr"], 0.2514, places=4)
        self.assertAlmostEqual(d["strategies"]["v6_balanced"]["all"]["cagr"], 0.1904, places=4)

    def test_dsr_counts_are_8_and_110_and_all_zero(self) -> None:
        for key, s in self.d["strategies"].items():
            self.assertEqual(set(s["dsr"]), {"n_trials_8", "n_trials_110"}, key)
            self.assertEqual(s["dsr"]["n_trials_8"], 0.0, key)
            self.assertEqual(s["dsr"]["n_trials_110"], 0.0, key)

    def test_win_stats_match_trades(self) -> None:
        for key in ("v6_high", "E1_family_high", "E2_family_res_high", "E2_family_res_balanced"):
            ref = sem.win_stats(self.trades[self.trades["strategy"].eq(key)], ppy=12)
            got = self.d["strategies"][key]["win_stats"]
            for field in ("win_rate", "profit_factor", "payoff_ratio", "median_net", "min_net", "n"):
                self.assertEqual(got[field], ref[field], (key, field))
        e2 = self.d["strategies"]["E2_family_res_high"]
        self.assertAlmostEqual(e2["all"]["cagr"], 0.0567, places=4)
        self.assertAlmostEqual(e2["win_stats"]["win_rate"], 0.5, places=3)
        self.assertAlmostEqual(e2["win_stats"]["profit_factor"], 1.341, places=2)
        self.assertAlmostEqual(e2["win_stats"]["payoff_ratio"], 1.341, places=2)
        self.assertLess(e2["mdd_monthly_path"], -0.25)
        self.assertLess(e2["yearly"]["2023"], 0.0)
        self.assertLess(e2["yearly"]["2026"], 0.0)
        self.assertGreater(e2["win_stats"]["yearly_win_rate"]["2026"], 0.4)

    def test_monthly_improves_e2_but_not_vs_v6(self) -> None:
        d = self.d
        mv = d["monthly_vs_quarterly"]
        self.assertGreater(mv["E2_high_monthly_cagr"], mv["E2_high_quarterly_cagr"])
        self.assertGreater(mv["E2_high_monthly_win_rate"], mv["E2_high_quarterly_win_rate"])
        self.assertAlmostEqual(mv["E2_high_quarterly_cagr"], 0.04605, places=3)
        self.assertAlmostEqual(mv["E2_high_quarterly_win_rate"], 0.375, places=3)
        self.assertAlmostEqual(mv["E2_high_monthly_win_rate"], 0.5, places=3)
        ms = d["monthly_success"]
        self.assertFalse(ms["E2_beats_v6_monthly_high"])
        self.assertFalse(ms["E2_beats_v6_monthly_balanced"])
        self.assertTrue(ms["E2_monthly_improves_cagr_vs_quarterly"])
        self.assertTrue(ms["E2_monthly_improves_win_rate_vs_quarterly"])
        self.assertTrue(ms["E2_monthly_beats_quarterly_on_both"])
        comp = d["comparisons"]["E2_family_res_high"]
        self.assertLess(comp["enh_minus_v6_cagr_pp"], -19.0)
        self.assertLess(comp["win_vs_v6"], 0.5)
        self.assertEqual(comp["periods"], 48)

    def test_quarterly_context_is_historical_win_stats(self) -> None:
        q = self.d["quarterly_context"]
        self.assertAlmostEqual(q["E2_family_res_high"]["win_rate"], 0.375, places=3)
        self.assertAlmostEqual(q["E2_family_res_high"]["annualized_geometric"], 0.04605, places=3)
        self.assertAlmostEqual(q["v6_high"]["win_rate"], 0.75, places=3)
        self.assertIn("quarterly results are only historical context", " ".join(self.d["caveats"]).lower())

    def test_no_quarterly_rebalancing_and_costs_are_disclosed(self) -> None:
        self.assertIn("cannot rebalance quarterly", " ".join(self.d["caveats"]))
        e2 = self.d["strategies"]["E2_family_res_high"]
        self.assertGreater(e2["all"]["total_cost"], 0.078)
        self.assertGreater(e2["all"]["avg_turnover"], 1.5)
        self.assertGreater(e2["cost_stress2_all"]["cagr"], 0.0)


if __name__ == "__main__":
    unittest.main()
