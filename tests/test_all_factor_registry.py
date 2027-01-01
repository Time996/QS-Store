from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class AllFactorAuditOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads((ROOT / "reports" / "all_factor_audit_v1.json").read_text(encoding="utf-8"))
        cls.csv = pd.read_csv(ROOT / "reports" / "all_factor_audit_ic.csv")

    def test_scope_counts_and_exclusion_accounting(self) -> None:
        a = self.audit
        self.assertEqual(a["schema"], "all_factor_audit_v1")
        self.assertEqual(a["n_factors"], 691)
        self.assertEqual(a["n_imported"], 691)
        self.assertEqual(a["n_excluded"], 232)
        self.assertEqual(a["catalog_total"], 923)
        self.assertEqual(len(a["factor_names"]), 691)
        self.assertEqual(len(set(a["factor_names"])), 691)
        self.assertEqual(len(a["excluded_factors"]), 232)
        self.assertEqual(set(self.csv["factor"]), set(a["factor_names"]))
        self.assertEqual(len(self.csv), 691)
        excluded = {e["factor"] for e in a["excluded_factors"]}
        self.assertEqual(len(excluded), 232)
        self.assertEqual(excluded & set(a["factor_names"]), set())

    def test_candidate_rule_is_broad_and_not_called_strong(self) -> None:
        a = self.audit
        self.assertEqual(a["candidate_count"], int(self.csv["candidate"].sum()))
        self.assertEqual(a["candidate_count"], 613)
        self.assertEqual(a["candidate_count_new"], 589)
        self.assertIn("coverage_full>=0.80", a["candidate_rule"])
        self.assertIn("q_full<=0.10", a["candidate_rule"])
        # Candidate rule must be internally consistent; all Alpha360 pass, announcement none.
        src = self.csv.groupby("source")["candidate"].sum().to_dict()
        self.assertEqual(int(src["qlib_alpha360_impl"]), 360)
        self.assertEqual(int(src["announcement_pit_v1"]), 0)
        self.assertEqual(int(src["derived6_fullA_v2"]), 6)

    def test_truncation_and_data_quality_disclosure(self) -> None:
        ta = self.audit["truncation_audit"]
        self.assertTrue(ta["pass"])
        for fam in ("alpha360", "alpha101", "derived6"):
            self.assertEqual(set(ta[fam]), {"2022-06-30", "2025-06-30"})
            for v in ta[fam].values():
                self.assertTrue(v["pass"], (fam, v["failed_factors"]))
                self.assertEqual(v["finite_mismatch"], 0)
        dq = self.audit["data_quality"]
        self.assertEqual(dq["null_pctchg_daily_rows"], 12874)
        self.assertEqual(dq["null_pctchg_codes"], 1069)
        self.assertEqual(dq["audit_sample_eligible_rows"], 351223)
        self.assertEqual(dq["audit_sample_affected"]["ret_250_below_minus_50pct_rows"], 14932)
        self.assertEqual(dq["audit_sample_affected"]["ret_20_below_minus_50pct_rows"], 815)
        self.assertEqual(set(dq["affected_existing_factors"]), {"ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250"})
        flagged = self.csv[self.csv["data_quality_flag"] != "none"]["factor"].tolist()
        self.assertEqual(set(flagged), {"ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250"})

    def test_top_incremental_names_present(self) -> None:
        names = [r["factor"] for r in self.audit["top_incremental_ic"][:5]]
        self.assertEqual(names[0], "gap_open_20")
        self.assertIn("VWAP0", names)
        self.assertIn("OPEN0", names)


class AllFactorRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = json.loads((ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
        cls.wl = json.loads((ROOT / "data_lake" / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))
        cls.by_id = {e["id"]: e for e in cls.reg["factors"]}

    def test_catalog_and_status_counts(self) -> None:
        r = self.reg
        self.assertEqual(r["factor_count"], 923)
        self.assertEqual(r["status_counts"], {
            "pending_audit": 676, "planned_import": 192, "legacy_unverified": 47,
            "planned": 7, "banned": 1,
        })
        self.assertEqual(sum(1 for e in r["factors"] if e.get("allowed_in_new_research")), 0)
        self.assertEqual(self.wl["active"], [])
        self.assertEqual(r["catalog_version"], "v3-all-factor-import")
        self.assertEqual(r["all_factor_audit"]["imported"], 691)
        self.assertEqual(r["all_factor_audit"]["excluded"], 232)

    def test_alpha360_imported_but_not_promoted(self) -> None:
        q = [e for e in self.reg["factors"] if e["family"] == "qlib_alpha360"]
        self.assertEqual(len(q), 360)
        self.assertTrue(all(e["source"] == "qlib_alpha360_impl" for e in q))
        self.assertTrue(all(e["status"] == "pending_audit" for e in q))
        self.assertTrue(all(e.get("fullA_audit") for e in q))
        self.assertTrue(all(e.get("fullA_ic_mean") is not None for e in q))

    def test_fullA_evidence_and_exclusions(self) -> None:
        with_evidence = [e for e in self.reg["factors"] if e.get("fullA_audit")]
        self.assertEqual(len(with_evidence), 691)
        self.assertEqual(len([e for e in self.reg["factors"] if e["source"] == "derived_daily_bars_v2"
                              and e["status"] == "pending_audit"]), 6)
        self.assertEqual(len([e for e in self.reg["factors"] if e["source"] == "user_alpha_v1"
                              and e.get("fullA_audit")]), 107)
        self.assertEqual(len([e for e in self.reg["factors"] if e["source"] == "worldquant_alpha101_impl"
                              and e.get("fullA_audit")]), 22)
        self.assertEqual(self.by_id["Alpha183"]["status"], "banned")
        self.assertFalse(self.by_id["Alpha183"]["allowed_in_new_research"])
        self.assertNotIn("fullA_audit", self.by_id["Alpha17"])
        self.assertEqual(self.by_id["Alpha17"]["status"], "pending_audit")
        self.assertIn("null pctChg", self.reg["data_version_warnings"]["fullA_v2"])


class MlV3OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        p = ROOT / "reports" / "ml_selection_all_study.json"
        if not p.exists():
            raise unittest.SkipTest("ML v3 study output absent")
        cls.m = json.loads(p.read_text(encoding="utf-8"))

    def test_schema_and_pool(self) -> None:
        m = self.m
        self.assertEqual(m["schema"], "ml_selection_all_study_v1")
        self.assertEqual(m["protocol"], "docs/全因子导入与选强_预注册.md")
        self.assertEqual(m["instrument"]["candidate_pool_size"], 691)
        self.assertEqual(m["instrument"]["primary"], "fusion_high")
        self.assertEqual(m["instrument"]["dsr_trials"], {"new_ml": 8, "conservative_prior_plus_new": 94})
        self.assertEqual(m["instrument"]["max_features"], 31)
        self.assertEqual(m["data"]["candidate_pool_size"], 691)
        self.assertEqual(m["v6_benchmark_check"]["high"]["max_abs_diff"], 0.0)
        self.assertEqual(m["v6_benchmark_check"]["balanced"]["max_abs_diff"], 0.0)

    def test_selection_and_fallback(self) -> None:
        folds = self.m["fold_details"]
        self.assertEqual([f["fold_year"] for f in folds], [2023, 2024, 2025, 2026])
        for f in folds:
            self.assertEqual(f["n_selected"], 30)
            self.assertEqual(f["n_features"], 31)
            self.assertFalse(f["fallback"])
            self.assertEqual(f["fallback_added"], 0)
            self.assertEqual(len(f["selected_factors"]), 30)
            self.assertEqual(f["window_months"], 24)
            self.assertLessEqual(f["train_last"], f["selection_date"])
        self.assertEqual(self.m["selection_frequency"]["n_unique_selected"], 82)
        self.assertTrue(any(f["selected_factors"] for f in folds))

    def test_strategies_and_primary_result(self) -> None:
        m = self.m
        self.assertEqual(len(m["strategies"]), 10)
        for model in ("ridge", "gbdt", "mlp", "fusion"):
            for profile in ("high", "balanced"):
                self.assertIn(f"{model}_{profile}", m["strategies"])
        v6 = m["strategies"]["v6_high"]["all"]["cagr"]
        self.assertAlmostEqual(v6, 0.2482, places=4)
        for model in ("ridge", "gbdt", "mlp", "fusion"):
            self.assertLess(m["strategies"][f"{model}_high"]["all"]["cagr"], v6)
            self.assertEqual(m["strategies"][f"{model}_high"]["dsr"]["n_trials_8"], 0.0)
            self.assertEqual(m["strategies"][f"{model}_high"]["dsr"]["n_trials_94"], 0.0)
        fusion = m["strategies"]["fusion_high"]["all"]["cagr"]
        self.assertAlmostEqual(fusion, 0.1047, places=4)
        self.assertLess(m["comparisons"]["fusion_high"]["ml_minus_v6_cagr_pp"], 0)
        self.assertEqual(m["comparisons"]["fusion_high"]["benchmark"], "v6_high")
        self.assertIn("ridge", m["monthly_ic"])
        caveats = " ".join(m["caveats"])
        self.assertIn("691", caveats)
        self.assertIn("923", caveats)

    def test_prior_studies_and_csv_outputs(self) -> None:
        m = self.m
        self.assertTrue(m["prior_studies"]["v1"]["available"])
        self.assertTrue(m["prior_studies"]["v2"]["available"])
        for name in ("ml_selection_all_predictions.csv", "ml_selection_all_picks.csv",
                     "ml_selection_all_trades.csv", "ml_selection_all_monthly_ic.csv"):
            p = ROOT / "reports" / name
            self.assertTrue(p.exists(), name)
            self.assertGreater(p.stat().st_size, 0, name)
        pred = pd.read_csv(ROOT / "reports" / "ml_selection_all_predictions.csv", nrows=5)
        for c in ("date", "code", "fwd_20", "ridge", "gbdt", "mlp", "fusion"):
            self.assertIn(c, pred.columns)


class AllFactorPagesTests(unittest.TestCase):
    def test_factor_and_ml_pages_show_v3_and_data_quality(self) -> None:
        f = ROOT / "reports" / "factors.html"
        m = ROOT / "reports" / "ml.html"
        if not f.exists() or not m.exists():
            self.skipTest("rendered pages absent")
        ft = f.read_text(encoding="utf-8")
        for s in ("全因子导入与选强", "691", "232", "613", "gap_open_20", "数据质量警示"):
            self.assertIn(s, ft)
        mt = m.read_text(encoding="utf-8")
        for s in ("全因子池 v3", "691", "10.47%", "18.74%", "选强", "DSR(94)"):
            self.assertIn(s, mt)


if __name__ == "__main__":
    unittest.main()
