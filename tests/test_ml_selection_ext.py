"""Schema/leakage checks for the wider-information v6-constrained ML study."""
import json
import unittest
from pathlib import Path

import pandas as pd


class MLSelectionExtOutputTests(unittest.TestCase):
    def _load(self):
        root = Path(__file__).resolve().parents[1]
        p = root / "reports" / "ml_selection_ext_study.json"
        if not p.exists():
            self.skipTest("ML ext output absent")
        return root, json.loads(p.read_text(encoding="utf-8"))

    def _strategy(self, d, key):
        return d["strategies"][key]["all"]

    def test_schema_and_v6_identity(self):
        _root, d = self._load()
        self.assertEqual(d["schema"], "ml_selection_ext_study_v1")
        self.assertEqual(d["instrument"]["primary"], "fusion_high")
        self.assertEqual(d["instrument"]["trial_count"], 8)
        self.assertEqual(len(d["fold_details"]), 4)
        self.assertEqual(len(d["strategies"]), 10)
        self.assertEqual(len(d["comparisons"]), 8)
        self.assertEqual(len(d["monthly_ic"]), 4)
        for p in ("high", "balanced"):
            c = d["v6_benchmark_check"][p]
            self.assertEqual(c["max_abs_diff"], 0.0, p)
            self.assertTrue(c["yearly_match"], p)
        for k, v in d["strategies"].items():
            self.assertEqual(set(v["yearly"]), {"2023", "2024", "2025", "2026"}, k)
            self.assertIn("n_trials_8", v["dsr"], k)
            self.assertIn("n_trials_86", v["dsr"], k)
        self.assertEqual(d["monthly_ic"]["ridge"]["months"], 48)
        self.assertEqual(d["monthly_ic"]["fusion"]["months"], 48)

    def test_feature_selection_is_training_only_and_fixed_size(self):
        _root, d = self._load()
        for f in d["fold_details"]:
            self.assertEqual(f["n_features"], 68, f["fold_year"])
            self.assertEqual(f["n_selected"], 29, f["fold_year"])
            self.assertEqual(f["fallback_added"], 0, f["fold_year"])
            self.assertEqual(len(f["selected_alpha"]), 29, f["fold_year"])
            self.assertLessEqual(f["window"][1], f["train_last"], f["fold_year"])
            self.assertLess(f["window"][1], f["selection_date"], f["fold_year"])
        self.assertEqual(d["instrument"]["max_alpha_features"], 29)

    def test_wider_information_does_not_beat_v6(self):
        _root, d = self._load()
        self.assertAlmostEqual(d["strategies"]["fusion_high"]["all"]["cagr"], 0.126, places=4)
        self.assertAlmostEqual(d["strategies"]["v6_high"]["all"]["cagr"], 0.2482, places=4)
        for model in ("ridge", "gbdt", "mlp", "fusion"):
            for profile in ("high", "balanced"):
                self.assertLess(d["strategies"][f"{model}_{profile}"]["all"]["cagr"],
                                d["strategies"][f"v6_{profile}"]["all"]["cagr"],
                                f"{model}_{profile}")
        self.assertEqual(d["strategies"]["fusion_high"]["dsr"]["n_trials_8"], 0.0)
        self.assertEqual(d["strategies"]["fusion_high"]["dsr"]["n_trials_86"], 0.0)

    def test_file_counts_and_prior_comparison(self):
        root, d = self._load()
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_ext_predictions.csv")), 12000)
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_ext_picks.csv")), 128)
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_ext_trades.csv")), 160)
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_ext_monthly_ic.csv")), 192)
        self.assertIn("prior_study", d)
        self.assertEqual(d["prior_study"]["strategies"]["fusion_high"]["all"]["cagr"], 0.1446)
        self.assertTrue((root / "reports" / "factor_library_ext_v1.json").exists())
        self.assertEqual(d["factor_library_audit"], "reports/factor_library_ext_v1.json")


if __name__ == "__main__":
    unittest.main()
