"""Fast checks for the pre-registered cross-sectional ML selection study."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.pipeline.ml_selection import (
    FACTORS,
    FOLDS,
    ML_FEATURES,
    ML_TRIALS,
    MODELS,
    PROFILES,
    build_cross_sections,
    fold_design,
    rank01,
    selections_from_predictions,
    select_top_universe,
)


def _month_ends(start="2020-01-01", end="2026-12-31"):
    idx = pd.bdate_range(start, end)
    return pd.Series(idx, index=idx.to_period("M")).groupby(level=0).max().dt.strftime("%Y-%m-%d").tolist()


class FoldTests(unittest.TestCase):
    def setUp(self):
        self.me = _month_ends()
        self.label_end = {
            m: (pd.Timestamp(m) + pd.Timedelta(days=20)).strftime("%Y-%m-%d") for m in self.me
        }

    def test_label_maturity_and_annual_design(self):
        fold = fold_design(self.me, 2023, self.label_end)
        self.assertEqual(fold["selection_date"], "2022-12-30")
        self.assertEqual(len(fold["train_dates"]), 35)
        self.assertEqual(fold["train_dates"][0], "2020-01-31")
        self.assertEqual(fold["train_dates"][-1], "2022-11-30")
        self.assertLess(self.label_end[fold["train_dates"][-1]], fold["selection_date"])
        self.assertNotIn("2022-12-30", fold["train_dates"])
        self.assertEqual(len(fold["test_dates"]), 12)
        self.assertEqual(fold["test_dates"][0], "2022-12-30")
        self.assertEqual(fold["test_dates"][-1], "2023-11-30")
        self.assertEqual(fold["portfolio_signals"],
                         ["2022-12-30", "2023-03-31", "2023-06-30", "2023-09-29"])

    def test_last_fold_uses_only_matured_labels(self):
        fold = fold_design(self.me, 2026, self.label_end)
        self.assertEqual(fold["selection_date"], "2025-12-31")
        self.assertLess(self.label_end[fold["train_dates"][-1]], fold["selection_date"])
        self.assertEqual(fold["train_dates"][-1], "2025-11-28")
        self.assertEqual(fold["test_dates"][-1], "2026-11-30")
        self.assertEqual(FOLDS, (2023, 2024, 2025, 2026))


class FeatureTests(unittest.TestCase):
    def test_rank_keeps_missing_and_is_bounded(self):
        s = rank01(pd.Series([3.0, 1.0, 2.0, np.nan]))
        self.assertAlmostEqual(s.iloc[0], 1.0)
        self.assertAlmostEqual(s.iloc[1], 1 / 3)
        self.assertAlmostEqual(s.iloc[2], 2 / 3)
        self.assertTrue(np.isnan(s.iloc[3]))

    def _panel(self):
        rows = []
        for dt in ("2026-09-30", "2026-10-30"):
            for i in range(6):
                row = {"date": dt, "code": f"sh.60000{i}", "eligible_ic": 1,
                       "float_mcap": float(1e11 * (10 - i)),
                       "fwd_20": 0.01 * (i - 2), "industry": ["银行Ⅱ", "电力", "白酒Ⅱ"][i % 3]}
                for j, f in enumerate(FACTORS):
                    row[f] = float(j + i)
                rows.append(row)
        df = pd.DataFrame(rows)
        df.loc[df.index[1], "bp"] = np.nan
        return df

    def test_cross_section_features_and_target(self):
        df = self._panel()
        out = build_cross_sections(df)
        self.assertEqual(len(out), 12)
        self.assertEqual(list(out.columns)[:len(ML_FEATURES)], ML_FEATURES)
        self.assertTrue(set(ML_FEATURES).isdisjoint({"fwd_20", "_target"}))
        self.assertEqual(out[ML_FEATURES].isna().sum().sum(), 0)
        self.assertGreaterEqual(out[ML_FEATURES].min().min(), 0.0)
        self.assertLessEqual(out[ML_FEATURES].max().max(), 1.0)
        g = out[out["date"] == "2026-09-30"]
        self.assertAlmostEqual(g["bp"].iloc[1], 0.5)
        self.assertTrue(np.allclose(g["_target"], rank01(g["fwd_20"]) - 0.5))
        self.assertAlmostEqual(g["_target"].iloc[0], -1 / 3, places=12)
        self.assertEqual(out.groupby("date").size().tolist(), [6, 6])

    def test_universe_takes_250_largest(self):
        rows = []
        for i in range(300):
            rows.append({"date": "2026-09-30", "code": f"sh.{600000 + i}", "eligible_ic": 1,
                         "float_mcap": float(i), "fwd_20": 0.0})
        u = select_top_universe(pd.DataFrame(rows))
        self.assertEqual(len(u), 250)
        self.assertEqual(u["float_mcap"].min(), 50.0)


class SelectionTests(unittest.TestCase):
    def _universe(self):
        inds = ["银行Ⅱ", "炼化及贸易", "基础建设", "白酒Ⅱ", "电力", "通信设备"]
        rows = []
        for i in range(120):
            rows.append({
                "date": "2026-09-30", "code": f"sh.{600000 + i}", "eligible_ic": 1,
                "float_mcap": float(1e11 * (1 + (i % 20) * 0.1)),
                "industry": inds[i % len(inds)],
            })
        d = pd.DataFrame(rows)
        pred = d[["date", "code"]].copy()
        pred["ridge"] = np.sin(np.arange(len(d)) / 7.0)
        return d, pred

    def test_predictions_use_v6_caps_and_weights(self):
        d, pred = self._universe()
        for profile, pcfg in PROFILES.items():
            sel = selections_from_predictions(pred, d, "ridge", profile)
            self.assertEqual(len(sel), 1)
            row = sel.iloc[0]
            self.assertEqual(row["n_picks"], 30)
            self.assertEqual(len(row["picks"]), 30)
            weights = pd.Series(row["weights"])
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
            self.assertLessEqual(float(weights.max()), pcfg["max_stock"] + 1e-6)
            ind = d.set_index("code")["industry"]
            by_ind = weights.groupby(ind.reindex(weights.index)).sum()
            self.assertLessEqual(float(by_ind.max()), pcfg["max_industry"] + 1e-6)
            self.assertLessEqual(float(row["max_industry_weight"]), pcfg["max_industry"] + 1e-6)

    def test_model_feature_count_matches_preregistration(self):
        self.assertEqual(len(FACTORS), 32)
        self.assertEqual(len(ML_FEATURES), 33)
        self.assertEqual(ML_TRIALS, len(MODELS) * len(PROFILES))
        self.assertEqual(ML_TRIALS, 8)


class OutputTests(unittest.TestCase):
    def test_study_output_schema_and_benchmark_identity(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "reports" / "ml_selection_study.json"
        if not path.exists():
            self.skipTest("ML study output absent")
        d = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(d["schema"], "ml_selection_study_v1")
        self.assertEqual(d["instrument"]["primary"], "fusion_high")
        self.assertEqual(d["instrument"]["trial_count"], 8)
        self.assertEqual(len(d["fold_details"]), 4)
        self.assertEqual([x["train_rows"] for x in d["fold_details"]], [8750, 11750, 14750, 17750])
        self.assertEqual(len(d["monthly_ic"]), 4)
        self.assertEqual(len(d["strategies"]), 10)
        self.assertEqual(len(d["comparisons"]), 8)
        self.assertEqual(len(d["exploratory_posthoc_monthly"]["strategies"]), 10)
        for profile in ("high", "balanced"):
            check = d["v6_benchmark_check"][profile]
            self.assertEqual(check["max_abs_diff"], 0.0, profile)
            self.assertTrue(check["yearly_match"], profile)
        for key, v in d["strategies"].items():
            self.assertIn("all", v)
            self.assertIn("yearly", v)
            self.assertIn("mdd_monthly_path", v)
            self.assertIn("dsr", v)
            self.assertEqual(set(v["yearly"]), {"2023", "2024", "2025", "2026"}, key)
            self.assertIn("n_trials_8", v["dsr"])
            self.assertIn("n_trials_78", v["dsr"])
        for name in MODELS:
            self.assertIn(name, d["monthly_ic"], name)
            self.assertEqual(d["monthly_ic"][name]["months"], 48)
        # Every multi-year ML comparison has a block-bootstrap p value.
        for key, comp in d["comparisons"].items():
            self.assertEqual(comp["periods"], 16, key)
            self.assertIsNotNone(comp["delta_block_p"], key)
            self.assertEqual(set(comp["delta_by_return_year"]), {"2023", "2024", "2025", "2026"}, key)
        # File counts are part of the reproducibility contract.
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_picks.csv")), 128)
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_trades.csv")), 160)
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_predictions.csv")), 12000)
        self.assertEqual(len(pd.read_csv(root / "reports" / "ml_selection_monthly_ic.csv")), 192)

    def test_visual_page_exists_with_primary_numbers(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "reports" / "ml.html"
        if not path.exists():
            self.skipTest("ML visual page absent")
        txt = path.read_text(encoding="utf-8")
        self.assertIn("融合 high（预注册主比较）", txt)
        self.assertIn("14.46%", txt)
        self.assertIn("24.82%", txt)
        self.assertIn("8 / 8", txt)
        self.assertIn("crossmarket 横截面 ML", txt)
        self.assertIn("更正上一轮遗漏", txt)
        self.assertIn("更宽信息集 v2", txt)
        self.assertIn("12.60%", txt)
        self.assertEqual(txt.count('id="ql-site-nav"'), 1)


if __name__ == "__main__":
    unittest.main()
