"""Fast synthetic tests for the pre-registered all-factor ML v3 study.

No full data loads and no ``main()`` runs.  Study-output schema tests skip when
the local report files have not been generated yet.
"""

import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from quantlab.pipeline import ml_selection_all as m


ROOT = Path(__file__).resolve().parents[1]


def _panel(months, n_rows=150, seed=11):
    """Synthetic monthly top-250-like panel with a random fwd_20 target."""
    rng = np.random.default_rng(seed)
    n = len(months) * n_rows
    frame = pd.DataFrame(
        {
            "date": np.repeat(months, n_rows),
            "code": np.tile([f"sh.{600000 + i:06d}" for i in range(n_rows)], len(months)),
            "fwd_20": rng.normal(size=n),
        }
    )
    return frame, rng


def _dummy_sources():
    return {
        "existing": [f"existing_{i:03d}" for i in range(32)],
        "alpha158": [f"a158_{i:03d}" for i in range(158)],
        "announcement": [f"ann_{i}" for i in range(6)],
        "alpha360": [f"a360_{i:03d}" for i in range(360)],
        "user_alpha": [f"user_{i:03d}" for i in range(107)],
        "alpha101": [f"a101_{i:03d}" for i in range(22)],
        "derived6": [f"d6_{i}" for i in range(6)],
    }


class ProtocolConstantsTests(unittest.TestCase):
    def test_protocol_constants(self):
        self.assertEqual(m.SCHEMA, "ml_selection_all_study_v1")
        self.assertEqual(m.PROTOCOL, "docs/全因子导入与选强_预注册.md")
        self.assertEqual(m.CANDIDATE_POOL_SIZE, 691)
        self.assertEqual(sum(m.SOURCE_COUNTS.values()), 691)
        self.assertEqual(m.TRAIN_WINDOW, 24)
        self.assertEqual(m.MAX_SELECTED, 30)
        self.assertEqual(m.FALLBACK_MIN, 10)
        self.assertAlmostEqual(m.CORR_THRESHOLD, 0.85)
        self.assertAlmostEqual(m.COVERAGE_MIN, 0.80)
        self.assertEqual(m.MIN_VALID_PAIRS, 100)
        self.assertEqual(m.FIXED_FEATURE, "log_float_mcap")
        self.assertEqual(m.TRIALS_NEW, 8)
        self.assertEqual(m.PRIOR_DSR_TRIALS, 86)
        self.assertEqual(m.DSR_CONSERVATIVE, 94)
        self.assertEqual(m.PRIOR_DSR_TRIALS + m.TRIALS_NEW, m.DSR_CONSERVATIVE)
        self.assertEqual(m.MODELS, ("ridge", "gbdt", "mlp", "fusion"))
        self.assertEqual(len(m.FOLDS), 4)
        self.assertEqual(len(set(m.ML_STRATEGY_KEYS)), 8)
        self.assertEqual(m.OUT_JSON.name, "ml_selection_all_study.json")
        self.assertEqual(m.OUT_PREDICTIONS.name, "ml_selection_all_predictions.csv")
        self.assertEqual(m.OUT_PICKS.name, "ml_selection_all_picks.csv")
        self.assertEqual(m.OUT_TRADES.name, "ml_selection_all_trades.csv")
        self.assertEqual(m.OUT_IC.name, "ml_selection_all_monthly_ic.csv")

    def test_candidate_pool_assembly_validates_691_unique(self):
        pool = m._assemble_candidate_pool(**_dummy_sources())
        self.assertEqual(len(pool), 691)
        self.assertEqual(len(set(pool)), 691)
        self.assertEqual(pool[:32], _dummy_sources()["existing"])
        self.assertNotIn(m.FIXED_FEATURE, pool)

        short = _dummy_sources()
        short["derived6"] = short["derived6"][:-1]
        with self.assertRaises(ValueError):
            m._assemble_candidate_pool(**short)

        duplicate = _dummy_sources()
        duplicate["user_alpha"] = ["existing_000", *duplicate["user_alpha"][1:]]
        with self.assertRaises(ValueError):
            m._assemble_candidate_pool(**duplicate)

        clash = _dummy_sources()
        clash["derived6"] = ["date", *clash["derived6"][1:]]
        with self.assertRaises(ValueError):
            m._assemble_candidate_pool(**clash)

    def test_real_candidate_pool_is_691_unique(self):
        manifest = ROOT / "data_lake" / "factors" / "user_alpha_v1" / "manifest.json"
        audit = ROOT / "reports" / "factor_audit_v1.json"
        if not (manifest.exists() and audit.exists()):
            self.skipTest("user-factor metadata absent")
        pool = m.candidate_pool()
        self.assertEqual(len(pool), 691)
        self.assertEqual(len(set(pool)), 691)
        self.assertEqual(pool[:32], list(m.FACTORS))
        self.assertNotIn(m.FIXED_FEATURE, pool)
        for name in ("KLEN", "ann_age_td", "q360_open_00", "Alpha1", "wq001", "mom_12_1"):
            self.assertIn(name, pool)
        self.assertEqual(m.candidate_pool(), pool)


class SelectionMathTests(unittest.TestCase):
    def test_monthly_rank_ic_coverage_and_minimum_pairs(self):
        months = ["2026-09-30", "2026-10-30"]
        n_rows = 150
        frame, _ = _panel(months, n_rows=n_rows, seed=3)
        y = np.tile(np.arange(n_rows, dtype=float), len(months))
        frame["fwd_20"] = y
        frame["f_perfect"] = y.copy()
        frame["f_neg"] = -y
        low = y.copy()
        low[:40] = np.nan
        low[n_rows:n_rows + 40] = np.nan
        frame["f_lowcov"] = low
        edge = y.copy()
        edge[:30] = np.nan
        edge[n_rows:n_rows + 30] = np.nan
        frame["f_edge"] = edge
        thin = y.copy()
        thin[n_rows:n_rows + 51] = np.nan  # 99 valid pairs in month 2 -> excluded
        frame["f_thin"] = thin
        thin_edge = y.copy()
        thin_edge[n_rows:n_rows + 50] = np.nan  # exactly 100 valid pairs -> included
        frame["f_thin_edge"] = thin_edge
        frame["f_const"] = 1.0
        factors = ["f_perfect", "f_neg", "f_lowcov", "f_edge", "f_thin", "f_thin_edge", "f_const"]

        stats = m.monthly_rank_ic(frame, factors)
        self.assertAlmostEqual(stats["f_perfect"]["mean_ic"], 1.0)
        self.assertEqual(stats["f_perfect"]["n_months"], 2)
        self.assertEqual(stats["f_perfect"]["coverage"], 1.0)
        self.assertAlmostEqual(stats["f_neg"]["mean_ic"], -1.0)
        self.assertAlmostEqual(stats["f_lowcov"]["coverage"], 220 / 300)
        self.assertAlmostEqual(stats["f_lowcov"]["mean_ic"], 1.0)  # IC exists, coverage excludes it
        self.assertAlmostEqual(stats["f_edge"]["coverage"], 0.80)
        self.assertEqual(stats["f_edge"]["n_months"], 2)
        self.assertAlmostEqual(stats["f_thin"]["coverage"], 249 / 300)
        self.assertEqual(stats["f_thin"]["n_months"], 1)
        self.assertAlmostEqual(stats["f_thin"]["mean_ic"], 1.0)
        self.assertAlmostEqual(stats["f_thin_edge"]["coverage"], 250 / 300)
        self.assertEqual(stats["f_thin_edge"]["n_months"], 2)
        self.assertIsNone(stats["f_const"]["mean_ic"])
        self.assertEqual(stats["f_const"]["n_months"], 0)

        eligible = m.rank_eligible(stats)
        self.assertEqual(set(eligible), {"f_perfect", "f_neg", "f_edge", "f_thin", "f_thin_edge"})
        self.assertNotIn("f_lowcov", eligible)
        self.assertNotIn("f_const", eligible)

    def test_eligible_ordering_uses_abs_ic_then_coverage_then_name(self):
        stats = {
            "f_b": {"mean_ic": 0.08, "coverage": 0.95},
            "f_a": {"mean_ic": 0.10, "coverage": 0.90},
            "f_c": {"mean_ic": -0.10, "coverage": 0.90},
            "f_d": {"mean_ic": None, "coverage": 1.0},
            "f_e": {"mean_ic": 0.20, "coverage": 0.79},
            "f_f": {"mean_ic": 0.10, "coverage": 0.95},
        }
        self.assertEqual(m.rank_eligible(stats), ["f_f", "f_a", "f_c", "f_b"])

    def test_average_abs_rank_corr_fills_missing_with_half_and_skips_constants(self):
        frame = pd.DataFrame(
            {
                "date": ["2026-09-30"] * 4,
                "code": ["a", "b", "c", "d"],
                "a": [10.0, 20.0, 30.0, 40.0],
                "b": [10.0, 20.0, 30.0, np.nan],
                "c": [10.0, 20.0, 30.0, 40.0],
                "const": [1.0, 1.0, 1.0, 1.0],
            }
        )
        corr = m.average_abs_rank_corr(frame, ["a", "b", "c", "const"])
        rank_a = pd.Series([0.25, 0.5, 0.75, 1.0])
        rank_b = pd.Series([1 / 3, 2 / 3, 1.0, 0.5])
        expected = abs(float(np.corrcoef(rank_a, rank_b)[0, 1]))
        self.assertAlmostEqual(corr.loc["a", "b"], expected, places=12)
        self.assertAlmostEqual(corr.loc["b", "a"], expected, places=12)
        self.assertAlmostEqual(corr.loc["a", "c"], 1.0)
        self.assertEqual(corr.loc["a", "const"], 0.0)
        self.assertEqual(corr.loc["const", "const"], 0.0)
        self.assertAlmostEqual(corr.loc["a", "a"], 1.0)

    def test_greedy_dedup_strict_threshold_and_max_selected(self):
        factors = ["a", "b", "c", "d"]
        corr = pd.DataFrame(
            [
                [1.00, 0.85, 0.20, 0.30],
                [0.85, 1.00, 0.20, 0.30],
                [0.20, 0.20, 1.00, 0.10],
                [0.30, 0.30, 0.10, 1.00],
            ],
            index=factors,
            columns=factors,
        )
        selected, skipped = m.greedy_dedup(factors, corr)
        self.assertEqual(selected, ["a", "b", "c", "d"])  # 0.85 is not > 0.85
        self.assertEqual(skipped, {})
        selected, _ = m.greedy_dedup(factors, corr, max_selected=2)
        self.assertEqual(selected, ["a", "b"])

        above = corr.copy()
        above.loc["b", "a"] = 0.8501
        above.loc["a", "b"] = 0.8501
        selected, skipped = m.greedy_dedup(factors, above)
        self.assertEqual(selected, ["a", "c", "d"])
        self.assertEqual(list(skipped), ["b"])
        self.assertAlmostEqual(skipped["b"], 0.8501)

    def test_select_features_caps_at_30_and_adds_fixed_log_mcap(self):
        months = ["2026-09-30", "2026-10-30"]
        frame, rng = _panel(months, n_rows=150, seed=21)
        factors = []
        for i in range(35):
            name = f"f{i:02d}"
            frame[name] = rng.normal(size=len(frame))
            factors.append(name)
        selected, screen = m.select_features(frame, months, factors=factors)
        self.assertEqual(screen["n_eligible"], 35)
        self.assertEqual(screen["n_selected"], 30)
        self.assertEqual(len(selected), 30)
        self.assertEqual(selected, screen["eligible_order"][:30])
        self.assertFalse(screen["fallback"])
        self.assertEqual(screen["fallback_added"], 0)
        self.assertEqual(screen["n_dedup_skipped"], 0)
        features = m.model_features(selected)
        self.assertEqual(len(features), 31)
        self.assertEqual(features[-1], "log_float_mcap")
        self.assertEqual(len(screen["selected_factor_stats"]), 30)

    def test_select_features_dedups_highly_correlated_pair(self):
        months = ["2026-09-30", "2026-10-30"]
        frame, rng = _panel(months, n_rows=150, seed=22)
        n = len(frame)
        for i in range(12):
            frame[f"f{i:02d}"] = rng.normal(size=n)
        frame["dup_hi"] = frame["fwd_20"] + 0.05 * rng.normal(size=n)
        frame["dup_lo"] = frame["fwd_20"] + 0.08 * rng.normal(size=n)
        factors = [f"f{i:02d}" for i in range(12)] + ["dup_hi", "dup_lo"]

        selected, screen = m.select_features(frame, months, factors=factors)
        pair = {"dup_hi", "dup_lo"} & set(selected)
        self.assertEqual(len(pair), 1)
        self.assertIn(selected[0], {"dup_hi", "dup_lo"})
        self.assertGreaterEqual(screen["n_dedup_skipped"], 1)
        self.assertFalse(screen["fallback"])
        self.assertEqual(screen["n_selected"], 13)
        self.assertEqual(screen["n_eligible"], 14)
        self.assertEqual(screen["fallback_added"], 0)

    def test_fallback_adds_highest_ic_eligible_ignoring_correlation(self):
        months = ["2026-09-30", "2026-10-30"]
        frame, rng = _panel(months, n_rows=150, seed=23)
        n = len(frame)
        y = frame["fwd_20"].to_numpy()
        factors = []
        for i, scale in enumerate(np.linspace(0.05, 0.16, 12)):
            name = f"c{i:02d}"
            frame[name] = y + scale * rng.normal(size=n)
            factors.append(name)

        selected, screen = m.select_features(frame, months, factors=factors)
        self.assertEqual(screen["n_eligible"], 12)
        self.assertTrue(screen["fallback"])
        self.assertEqual(screen["fallback_added"], 9)
        self.assertEqual(screen["coverage_relaxed_added"], 0)
        self.assertEqual(screen["n_selected"], 10)
        self.assertEqual(screen["n_dedup_skipped"], 11)
        self.assertEqual(selected, screen["eligible_order"][:10])
        self.assertEqual(screen["fallback_factors"], screen["eligible_order"][1:10])

    def test_fallback_relaxes_coverage_when_fewer_than_10_eligible(self):
        months = ["2026-09-30", "2026-10-30"]
        frame, rng = _panel(months, n_rows=150, seed=24)
        n = len(frame)
        factors = []
        for i in range(6):
            name = f"e{i:02d}"
            frame[name] = rng.normal(size=n)
            factors.append(name)
        low_factors = []
        for i in range(8):
            name = f"l{i:02d}"
            vals = rng.normal(size=n)
            vals[:45] = np.nan
            vals[150:195] = np.nan
            frame[name] = vals
            low_factors.append(name)
        factors += low_factors

        selected, screen = m.select_features(frame, months, factors=factors)
        stats = screen["factor_stats"]
        eligible = [f for f in factors if stats[f]["mean_ic"] is not None and stats[f]["coverage"] >= m.COVERAGE_MIN]
        low = [f for f in factors if stats[f]["mean_ic"] is not None and stats[f]["coverage"] < m.COVERAGE_MIN]
        self.assertEqual(len(eligible), 6)
        self.assertEqual(len(low), 8)
        self.assertEqual(screen["n_eligible"], 6)
        self.assertTrue(screen["fallback"])
        self.assertEqual(screen["fallback_added"], 4)
        self.assertEqual(screen["coverage_relaxed_added"], 4)
        self.assertEqual(screen["n_selected"], 10)
        low_sorted = sorted(low, key=lambda f: (-abs(stats[f]["mean_ic"]), -stats[f]["coverage"], f))
        self.assertEqual(selected, screen["eligible_order"] + low_sorted[:4])


class CausalityTests(unittest.TestCase):
    def _synthetic_fold(self):
        months = pd.date_range("2020-01-31", periods=29, freq="ME").strftime("%Y-%m-%d").tolist()
        train_dates, test_dates = months[:26], months[26:]
        n_rows = 110
        rng = np.random.default_rng(31)
        n = len(months) * n_rows
        raw = pd.DataFrame(
            {
                "date": np.repeat(months, n_rows),
                "code": np.tile([f"sh.{600000 + i:06d}" for i in range(n_rows)], len(months)),
                "fwd_20": rng.normal(size=n),
            }
        )
        for i in range(14):
            raw[f"f{i:02d}"] = rng.normal(size=n)
        exact_end = raw[raw["date"].isin(train_dates)][["date", "code"]].copy()
        exact_end["label_end"] = (
            pd.to_datetime(exact_end["date"]) + pd.Timedelta(days=20)
        ).dt.strftime("%Y-%m-%d")
        fold = {
            "fold_year": 2022,
            "selection_date": test_dates[0],
            "train_dates": train_dates,
            "test_dates": test_dates,
            "portfolio_signals": [],
        }
        return raw, fold, exact_end, train_dates, test_dates

    def test_test_period_and_old_train_perturbations_do_not_change_selection(self):
        raw, fold, exact_end, train_dates, test_dates = self._synthetic_fold()
        factors = [f"f{i:02d}" for i in range(14)]
        selected_a, screen_a = m.select_for_fold(raw, fold, exact_end=exact_end, factors=factors)
        self.assertEqual(len(selected_a), 14)
        self.assertEqual(screen_a["window"], [train_dates[-24], train_dates[-1]])
        self.assertEqual(screen_a["window_months"], 24)
        self.assertLess(screen_a["window"][1], fold["selection_date"])
        self.assertFalse(screen_a["fallback"])

        # Perturb only test-period features and labels.
        test_perturbed = raw.copy()
        test_mask = test_perturbed["date"].isin(test_dates)
        test_perturbed.loc[test_mask, factors] = 999.0
        test_perturbed.loc[test_mask, "fwd_20"] = -123.0
        selected_b, screen_b = m.select_for_fold(
            test_perturbed, fold, exact_end=exact_end, factors=factors
        )
        self.assertEqual(selected_b, selected_a)
        self.assertEqual(screen_b["eligible_order"], screen_a["eligible_order"])
        self.assertEqual(screen_b["selected_factor_stats"], screen_a["selected_factor_stats"])

        # Perturb training months older than the trailing 24-month window too.
        old_perturbed = test_perturbed.copy()
        old_mask = old_perturbed["date"].isin(train_dates[:-24])
        self.assertTrue(old_mask.any())
        old_perturbed.loc[old_mask, factors] = -999.0
        old_perturbed.loc[old_mask, "fwd_20"] = 456.0
        selected_c, screen_c = m.select_for_fold(
            old_perturbed, fold, exact_end=exact_end, factors=factors
        )
        self.assertEqual(selected_c, selected_a)
        self.assertEqual(screen_c["eligible_order"], screen_a["eligible_order"])
        self.assertEqual(screen_c["selected_factor_stats"], screen_a["selected_factor_stats"])


class FeatureTests(unittest.TestCase):
    def test_model_features_appends_log_mcap_and_enforces_limit(self):
        selected = [f"f{i:02d}" for i in range(30)]
        features = m.model_features(selected)
        self.assertEqual(features, selected + ["log_float_mcap"])
        self.assertEqual(len(features), 31)
        with self.assertRaises(ValueError):
            m.model_features([f"f{i:02d}" for i in range(31)])
        with self.assertRaises(ValueError):
            m.model_features(["f00", "log_float_mcap"])
        with self.assertRaises(ValueError):
            m.model_features(["f00", "f00"])

    def test_rank_model_features_matches_v2_winsorization_rules(self):
        n = 101
        vals = [float(i) for i in range(100)] + [1000.0]
        frame = pd.DataFrame(
            {
                "date": ["2026-09-30"] * n,
                "code": [f"sh.{600000 + i}" for i in range(n)],
                "f1": vals,
                "log_float_mcap": vals,
            }
        )
        ranked = m._rank_model_features(frame, ["f1", "log_float_mcap"])
        f1 = ranked["f1"].to_numpy()
        lm = ranked["log_float_mcap"].to_numpy()
        # Selected factors: 1-99% winsorization makes the top two (99, 1000) tie.
        self.assertAlmostEqual(f1[-1], f1[-2], places=15)
        self.assertAlmostEqual(f1[-1], 100.5 / 101, places=15)
        self.assertAlmostEqual(f1[0], f1[1], places=15)
        self.assertAlmostEqual(f1[0], 1.5 / 101, places=15)
        # Fixed log_float_mcap rank is pct-ranked without winsorization (v2 rule).
        np.testing.assert_allclose(lm, m.rank01(pd.Series(vals)).to_numpy())
        self.assertAlmostEqual(lm[-1], 1.0)

        missing = pd.DataFrame(
            {
                "date": ["2026-09-30"] * 4,
                "code": ["a", "b", "c", "d"],
                "f1": [1.0, np.nan, 2.0, 3.0],
                "log_float_mcap": [1.0, np.nan, 2.0, 3.0],
            }
        )
        ranked_missing = m._rank_model_features(missing, ["f1", "log_float_mcap"])
        self.assertEqual(ranked_missing.loc[1, "f1"], 0.5)
        self.assertEqual(ranked_missing.loc[1, "log_float_mcap"], 0.5)

    def test_model_frames_use_full_top250_cross_section_and_attach_target(self):
        raw = pd.DataFrame(
            {
                "date": ["2026-09-30"] * 4 + ["2026-10-30"] * 2,
                "code": [
                    "sh.600000", "sh.600001", "sh.600002", "sh.600003",
                    "sh.600000", "sh.600001",
                ],
                "fwd_20": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "industry": ["银行"] * 6,
                "float_mcap": [4e9, 3e9, 2e9, 1e9, 2e9, 1e9],
                "f1": [10.0, np.nan, 20.0, 30.0, 5.0, np.nan],
            }
        )
        raw["log_float_mcap"] = np.log(raw["float_mcap"])
        train_labeled = pd.DataFrame(
            {
                "date": ["2026-09-30"] * 3,
                "code": ["sh.600000", "sh.600001", "sh.600002"],
                "fwd_20": [0.1, 0.2, 0.3],
                "_target": [1 / 3 - 0.5, 2 / 3 - 0.5, 1.0 - 0.5],
                "industry": ["银行"] * 3,
                "float_mcap": [4e9, 3e9, 2e9],
            }
        )
        fold = {
            "fold_year": 2027,
            "selection_date": "2026-09-30",
            "train_dates": ["2026-09-30"],
            "test_dates": ["2026-10-30"],
            "portfolio_signals": [],
        }
        train, test, features = m._model_frames(raw, fold, train_labeled, ["f1"])
        self.assertEqual(features, ["f1", "log_float_mcap"])
        self.assertEqual(len(train), 3)
        self.assertEqual(len(test), 2)
        self.assertNotIn("fwd_20", features)
        self.assertNotIn("_target", features)
        # Ranks use all 4 top250 rows on the training date, including the immature
        # sh.600003 row; ranking only matured rows would give 0.5 and 1.0 instead.
        by_code = train.set_index("code")
        self.assertAlmostEqual(by_code.loc["sh.600000", "f1"], 1 / 3)
        self.assertAlmostEqual(by_code.loc["sh.600001", "f1"], 0.5)
        self.assertAlmostEqual(by_code.loc["sh.600002", "f1"], 2 / 3)
        self.assertAlmostEqual(by_code.loc["sh.600000", "log_float_mcap"], 1.0)
        self.assertAlmostEqual(by_code.loc["sh.600001", "log_float_mcap"], 0.75)
        self.assertAlmostEqual(by_code.loc["sh.600002", "log_float_mcap"], 0.5)
        np.testing.assert_allclose(train["_target"], [1 / 3 - 0.5, 2 / 3 - 0.5, 1.0 - 0.5])
        # Test-date feature ranks are computed within that date's cross-section.
        test_by_code = test.set_index("code")
        self.assertAlmostEqual(test_by_code.loc["sh.600000", "f1"], 1.0)
        self.assertAlmostEqual(test_by_code.loc["sh.600001", "f1"], 0.5)


class ReportingTests(unittest.TestCase):
    def test_dsr_helper_uses_8_and_94_trials(self):
        with mock.patch.object(m, "deflated_sharpe_ratio", return_value={"dsr": 0.42}) as mocked:
            out = m._dsr_versions(np.linspace(-0.01, 0.02, 24))
        self.assertEqual(set(out), {"n_trials_8", "n_trials_94"})
        self.assertEqual(out, {"n_trials_8": 0.42, "n_trials_94": 0.42})
        self.assertEqual([call.kwargs["n_trials"] for call in mocked.call_args_list], [8, 94])

    def test_selection_frequency_counts_across_folds(self):
        folds = [
            {"fold_year": 2023, "selected_factors": ["a", "b"]},
            {"fold_year": 2024, "selected_factors": ["b", "c"]},
        ]
        out = m.selection_frequency(folds)
        self.assertEqual(out["n_folds"], 2)
        self.assertEqual(out["n_unique_selected"], 3)
        self.assertEqual(list(out["counts"].items()), [("b", 2), ("a", 1), ("c", 1)])
        self.assertEqual(out["folds_selected"], {"b": ["2023", "2024"], "a": ["2023"], "c": ["2024"]})

    def test_prior_headline_loads_v1_and_v2(self):
        v1 = ROOT / "reports" / "ml_selection_study.json"
        v2 = ROOT / "reports" / "ml_selection_ext_study.json"
        if not (v1.exists() and v2.exists()):
            self.skipTest("v1/v2 study outputs absent")
        h1 = m._prior_headline(v1)
        h2 = m._prior_headline(v2)
        self.assertTrue(h1["available"])
        self.assertTrue(h2["available"])
        self.assertEqual(h1["schema"], "ml_selection_study_v1")
        self.assertEqual(h2["schema"], "ml_selection_ext_study_v1")
        self.assertEqual(h1["source"], "reports/ml_selection_study.json")
        self.assertEqual(h2["source"], "reports/ml_selection_ext_study.json")
        for h in (h1, h2):
            self.assertIn("fusion_high", h["strategies"])
            self.assertIn("v6_high", h["strategies"])
            self.assertEqual(len(h["comparisons"]), 8)


class StudyOutputTests(unittest.TestCase):
    def _load(self):
        path = ROOT / "reports" / "ml_selection_all_study.json"
        if not path.exists():
            self.skipTest("ML v3 study output absent")
        return json.loads(path.read_text(encoding="utf-8"))

    def _csv(self, name):
        path = ROOT / "reports" / name
        if not path.exists():
            self.skipTest("ML v3 study output absent")
        return pd.read_csv(path)

    def test_output_schema_and_instrument(self):
        d = self._load()
        self.assertEqual(d["schema"], m.SCHEMA)
        self.assertEqual(d["protocol"], m.PROTOCOL)
        self.assertTrue(d["generated_at"])
        self.assertIn("panel", d["data"])
        self.assertIn("extension", d["data"])
        self.assertEqual(d["data"]["factor_sources"], m.SOURCE_COUNTS)
        self.assertEqual(d["data"]["candidate_pool_size"], 691)
        inst = d["instrument"]
        self.assertEqual(inst["primary"], "fusion_high")
        self.assertEqual(inst["trial_count"], 8)
        self.assertEqual(inst["prior_dsr_trials"], 86)
        self.assertEqual(inst["dsr_trials"], {"new_ml": 8, "conservative_prior_plus_new": 94})
        self.assertEqual(inst["candidate_pool_size"], 691)
        self.assertEqual(inst["max_selected"], 30)
        self.assertEqual(inst["fallback_min"], 10)
        self.assertAlmostEqual(inst["corr_threshold"], 0.85)
        self.assertEqual(inst["models"], list(m.MODELS))
        self.assertEqual(set(inst["profiles"]), set(m.PROFILES))
        self.assertIn("log_float_mcap", inst["feature_rule"])
        self.assertTrue(d["caveats"])
        for profile in ("high", "balanced"):
            check = d["v6_benchmark_check"][profile]
            self.assertEqual(check["max_abs_diff"], 0.0, profile)
            self.assertTrue(check["yearly_match"], profile)

    def test_output_fold_selection_and_frequency(self):
        d = self._load()
        self.assertEqual(len(d["fold_details"]), 4)
        counts = {}
        for fd in d["fold_details"]:
            for key in (
                "selection_date", "train_months", "selected_factors", "n_eligible",
                "n_selected", "fallback_added", "n_features", "window",
            ):
                self.assertIn(key, fd)
            self.assertGreaterEqual(fd["train_months"], 24)
            self.assertEqual(len(fd["selected_factors"]), fd["n_selected"])
            self.assertEqual(fd["n_features"], fd["n_selected"] + 1)
            self.assertLessEqual(fd["n_selected"], 30)
            self.assertLessEqual(fd["n_features"], 31)
            self.assertEqual(len(set(fd["selected_factors"])), fd["n_selected"])
            self.assertNotIn("log_float_mcap", fd["selected_factors"])
            self.assertEqual(fd["window_months"], 24)
            self.assertEqual(len(fd["window"]), 2)
            self.assertEqual(fd["window"][1], fd["train_last"])
            self.assertLess(fd["window"][1], fd["selection_date"])
            if fd["n_selected"] < 10:
                self.assertTrue(fd["fallback"])
            for f in fd["selected_factors"]:
                counts[f] = counts.get(f, 0) + 1
        freq = d["selection_frequency"]
        self.assertEqual(freq["n_folds"], 4)
        self.assertEqual(freq["n_unique_selected"], len(counts))
        self.assertEqual(freq["counts"], dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))))
        self.assertEqual(sum(freq["counts"].values()), sum(fd["n_selected"] for fd in d["fold_details"]))

    def test_output_strategies_prior_studies_and_csv(self):
        d = self._load()
        expected_keys = {"v6_high", "v6_balanced", *m.ML_STRATEGY_KEYS}
        self.assertEqual(set(d["strategies"]), expected_keys)
        for key, v in d["strategies"].items():
            self.assertIn("all", v, key)
            self.assertIn("yearly", v, key)
            self.assertEqual(set(v["yearly"]), {"2023", "2024", "2025", "2026"}, key)
            self.assertEqual(set(v["dsr"]), {"n_trials_8", "n_trials_94"}, key)
        self.assertEqual(set(d["comparisons"]), set(m.ML_STRATEGY_KEYS))
        for key, comp in d["comparisons"].items():
            self.assertEqual(comp["benchmark"], f"v6_{key.split('_', 1)[1]}", key)
            self.assertEqual(comp["periods"], 16, key)
            self.assertIsNotNone(comp["delta_block_p"], key)
        self.assertEqual(set(d["monthly_ic"]), set(m.MODELS))
        for name in m.MODELS:
            self.assertEqual(d["monthly_ic"][name]["months"], 48, name)

        self.assertIn("v1", d["prior_studies"])
        self.assertIn("v2", d["prior_studies"])
        for label, fname in (("v1", "ml_selection_study.json"), ("v2", "ml_selection_ext_study.json")):
            src_path = ROOT / "reports" / fname
            if not src_path.exists():
                continue
            src = json.loads(src_path.read_text(encoding="utf-8"))
            headline = d["prior_studies"][label]
            self.assertTrue(headline["available"], label)
            self.assertEqual(headline["schema"], src["schema"], label)
            if "fusion_high" in src.get("strategies", {}):
                self.assertEqual(
                    headline["strategies"]["fusion_high"]["all"],
                    src["strategies"]["fusion_high"]["all"],
                    label,
                )

        predictions = self._csv("ml_selection_all_predictions.csv")
        self.assertEqual(len(predictions), 12000)
        self.assertEqual(
            list(predictions.columns),
            ["date", "code", "fwd_20", "industry", "float_mcap", "fold_year", "ridge", "gbdt", "mlp", "fusion"],
        )
        picks = self._csv("ml_selection_all_picks.csv")
        self.assertEqual(len(picks), 128)
        self.assertEqual(list(picks.columns), ["strategy", "signal_date", "picks", "weights", "n_picks"])
        trades = self._csv("ml_selection_all_trades.csv")
        self.assertEqual(len(trades), 160)
        self.assertEqual(
            list(trades.columns),
            [
                "strategy", "signal_date", "end_date", "return_year", "period", "exposure", "gross",
                "turnover", "cost", "net", "net_stress2", "pool", "hs300", "missing_fwd", "n_picks",
                "max_weight", "max_industry_weight", "top_industry",
            ],
        )
        monthly_ic = self._csv("ml_selection_all_monthly_ic.csv")
        self.assertEqual(len(monthly_ic), 192)
        self.assertEqual(
            list(monthly_ic.columns),
            ["fold_year", "date", "model", "n", "rank_ic", "top30_spread"],
        )


if __name__ == "__main__":
    unittest.main()
