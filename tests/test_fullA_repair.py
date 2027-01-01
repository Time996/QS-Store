from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.pipeline import fullA_repair as rep


def _buggy_labels(pct: pd.Series) -> dict[str, pd.Series]:
    p = pd.to_numeric(pct, errors="coerce")
    # Reproduce fullA_v2's DuckDB greatest(1 + NULL/100, 1e-6) -> 1e-6 behavior.
    tr = np.exp(np.log(np.maximum(1.0 + p.fillna(-100.0) / 100.0, 0.000001)).cumsum())
    s = pd.Series(tr, index=p.index)
    out = {}
    for n in (1, 5, 20, 60, 120, 250):
        out[f"ret_{n}"] = s / s.shift(n) - 1.0
    for n in (1, 5, 20):
        out[f"fwd_{n}"] = s.shift(-n) / s - 1.0
    out["fwd_t1"] = s.shift(-2) / s.shift(-1) - 1.0
    return out


class FullARepairSyntheticTests(unittest.TestCase):
    def test_null_pctchg_is_zero_return_and_preserved_columns_unchanged(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=12).strftime("%Y-%m-%d").tolist()
        rows = []
        for code, pcts in (("A", [1.0, 1.0, 1.0, 1.0, None, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]),
                           ("B", [0.0] * 12)):
            pct = pd.Series([np.nan if x is None else x for x in pcts], dtype=float)
            labels = _buggy_labels(pct)
            for i, dt in enumerate(dates):
                row = {c: 0.0 for c in rep.ALL_COLS}
                row.update({"date": dt, "code": code, "close": 100.0, "pctChg": pct.iloc[i],
                            "eligible_ic": 1, "eligible_base": 1, "listing_days": 500,
                            "is_st_eff": 0, "source": "synthetic"})
                for c in rep.REPLACED_COLS:
                    row[c] = float(labels[c].iloc[i]) if np.isfinite(labels[c].iloc[i]) else np.nan
                rows.append(row)
        src = pd.DataFrame(rows, columns=rep.ALL_COLS)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source_panel = tmp / "source.parquet"
            source_float = tmp / "float_mcap.parquet"
            target_dir = tmp / "repair"
            target_panel = target_dir / "factor_panel.parquet"
            target_float = target_dir / "float_mcap.parquet"
            src.to_parquet(source_panel, index=False)
            pd.DataFrame({"date": dates, "code": ["A"] * 12, "float_mcap": 1.0}).to_parquet(source_float, index=False)
            saved = {k: getattr(rep, k) for k in ("SOURCE_PANEL", "SOURCE_FLOAT", "TARGET_DIR", "TARGET_PANEL", "TARGET_FLOAT")}
            old_defaults = rep.validate.__defaults__
            try:
                rep.SOURCE_PANEL = source_panel
                rep.SOURCE_FLOAT = source_float
                rep.TARGET_DIR = target_dir
                rep.TARGET_PANEL = target_panel
                rep.TARGET_FLOAT = target_float
                rep.validate.__defaults__ = (target_panel, source_panel)
                m = rep.build(rebuild=True, log=lambda *a, **k: None)
            finally:
                for k, v in saved.items():
                    setattr(rep, k, v)
                rep.validate.__defaults__ = old_defaults
            self.assertTrue(target_panel.exists())
            self.assertTrue(target_float.exists())
            out = pd.read_parquet(target_panel).sort_values(["code", "date"]).reset_index(drop=True)
            self.assertEqual(len(out), len(src))
            self.assertEqual(m["checks"]["preserved_column_hash_mismatches"], [])
            self.assertEqual(m["checks"]["changed_rows_outside_window_unexplained"], 0)
            a = out[out["code"] == "A"].reset_index(drop=True)
            # null pctChg at index 4: repaired ret_1 on that day is 0% (not -100%).
            self.assertAlmostEqual(float(a.loc[4, "ret_1"]), 0.0, places=8)
            # fwd_1 from day 3 to day 4 is 0% after repair, not -99.9999%.
            self.assertAlmostEqual(float(a.loc[3, "fwd_1"]), 0.0, places=8)
            self.assertAlmostEqual(float(a.loc[5, "ret_1"]), 0.01, places=8)
            self.assertTrue(pd.isna(a.loc[4, "pctChg"]))
            self.assertTrue(a["fwd_1"].dropna().gt(-0.9).all())
            self.assertTrue((out["close"] == 100.0).all())


class FullARepairOutputTests(unittest.TestCase):
    def test_repair_outputs_if_present(self) -> None:
        manifest = rep.TARGET_DIR / "manifest.json"
        if not manifest.exists():
            self.skipTest("local fullA_repair_v1 absent")
        m = json.loads(manifest.read_text(encoding="utf-8"))
        c = m["checks"]
        self.assertEqual(c["source_rows"], c["target_rows"])
        self.assertEqual(c["preserved_column_hash_mismatches"], [])
        self.assertEqual(c["changed_rows_outside_window_unexplained"], 0)
        self.assertEqual(c["eligible_month_end_extremes"]["fwd_1_lt_minus50"], 0)
        self.assertLess(c["target_extremes"]["fwd_1_lt_minus50"], c["source_extremes"]["fwd_1_lt_minus50"])


class FullARepairResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reports = rep.TARGET_DIR.parents[2] / "reports"

    def test_repaired_v6_and_published_v6_both_exist(self) -> None:
        old = self.reports / "composite_enhance_v6.json"
        new = self.reports / "fullA_repair_v6.json"
        if not new.exists():
            self.skipTest("repaired v6 output absent")
        o = json.loads(old.read_text(encoding="utf-8"))
        n = json.loads(new.read_text(encoding="utf-8"))
        # Published baseline is not overwritten.
        self.assertAlmostEqual(o["variants"]["quarterly_high"]["all"]["cagr"], 0.2482, places=4)
        self.assertAlmostEqual(n["variants"]["quarterly_high"]["all"]["cagr"], 0.2507, places=4)
        self.assertAlmostEqual(n["variants"]["quarterly_balanced"]["all"]["cagr"], 0.2330, places=4)
        self.assertIn("repair", n)
        self.assertEqual(n["comparison_to_v5"], {})
        self.assertIn("fullA_repair_v1", n["data_version"])
        self.assertTrue((self.reports / "fullA_repair_v6_selections.csv").exists())

    def test_repaired_audit_vs_published_audit(self) -> None:
        oldp = self.reports / "all_factor_audit_v1.json"
        newp = self.reports / "all_factor_audit_repair_v1.json"
        if not newp.exists():
            self.skipTest("repaired audit absent")
        o = json.loads(oldp.read_text(encoding="utf-8"))
        n = json.loads(newp.read_text(encoding="utf-8"))
        self.assertEqual(o["candidate_count"], 613)
        self.assertEqual(n["candidate_count"], 612)
        self.assertEqual(n["n_factors"], 691)
        self.assertEqual(n["n_excluded"], 232)
        self.assertIn("repair", n)
        self.assertLess(n["data_quality"]["audit_sample_affected"]["ret_250_below_minus_50pct_rows"], 14932)
        self.assertEqual(n["data_quality"]["audit_sample_affected"]["ret_20_below_minus_50pct_rows"], 80)
        self.assertTrue((self.reports / "all_factor_audit_repair_ic.csv").exists())

    def test_repaired_ml_studies_all_still_below_repaired_v6(self) -> None:
        v6p = self.reports / "fullA_repair_v6.json"
        if not v6p.exists():
            self.skipTest("repaired v6 absent")
        v6 = json.loads(v6p.read_text(encoding="utf-8"))
        v6_high = v6["variants"]["quarterly_high"]["all"]["cagr"]
        v6_bal = v6["variants"]["quarterly_balanced"]["all"]["cagr"]
        specs = [
            ("v1", "fullA_repair_ml_selection_study.json"),
            ("v2", "fullA_repair_ml_selection_ext_study.json"),
            ("v3", "fullA_repair_ml_selection_all_study.json"),
        ]
        for tag, name in specs:
            p = self.reports / name
            if not p.exists():
                self.skipTest(f"repaired {tag} output absent")
            d = json.loads(p.read_text(encoding="utf-8"))
            self.assertIn("repair", d, tag)
            self.assertIn("fullA_repair_v1", d["repair"]["panel"], tag)
            self.assertAlmostEqual(d["strategies"]["v6_high"]["all"]["cagr"], v6_high, places=4, msg=tag)
            self.assertAlmostEqual(d["strategies"]["v6_balanced"]["all"]["cagr"], v6_bal, places=4, msg=tag)
            models = ("ridge", "gbdt", "mlp", "fusion")
            for model in models:
                self.assertIn(f"{model}_high", d["strategies"], tag)
                self.assertIn(f"{model}_balanced", d["strategies"], tag)
                self.assertLess(d["strategies"][f"{model}_high"]["all"]["cagr"], v6_high, (tag, model))
                self.assertLess(d["strategies"][f"{model}_balanced"]["all"]["cagr"], v6_bal, (tag, model))
            self.assertEqual(d["comparisons"]["fusion_high"]["benchmark"], "v6_high", tag)
            if tag == "v3":
                self.assertEqual(d["instrument"]["dsr_trials"],
                                 {"new_ml": 8, "conservative_prior_plus_new": 94})
                for f in d["fold_details"]:
                    self.assertEqual(f["n_selected"], 30)
                    self.assertFalse(f["fallback"])

    def test_published_ml_v1_unchanged(self) -> None:
        p = self.reports / "ml_selection_study.json"
        if not p.exists():
            self.skipTest("published ML v1 absent")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertAlmostEqual(d["strategies"]["v6_high"]["all"]["cagr"], 0.2482, places=4)
        self.assertAlmostEqual(d["strategies"]["fusion_high"]["all"]["cagr"], 0.1446, places=4)
        self.assertAlmostEqual(d["strategies"]["gbdt_high"]["all"]["cagr"], 0.1890, places=4)

    def test_pages_show_repair_notice(self) -> None:
        f = self.reports / "factors.html"
        m = self.reports / "ml.html"
        if not f.exists() or not m.exists():
            self.skipTest("rendered pages absent")
        ft = f.read_text(encoding="utf-8")
        mt = m.read_text(encoding="utf-8")
        self.assertIn("复权修复敏感性重跑", ft)
        self.assertIn("25.07", ft)
        self.assertIn("数据修复敏感性", mt)
        self.assertIn("25.07", mt)

    def test_registry_records_repair_without_promotion(self) -> None:
        rp = rep.TARGET_DIR.parents[2] / "data_lake" / "factors" / "FACTOR_REGISTRY.json"
        wp = rep.TARGET_DIR.parents[2] / "data_lake" / "factors" / "factor_whitelist.json"
        if not rp.exists():
            self.skipTest("registry absent")
        reg = json.loads(rp.read_text(encoding="utf-8"))
        if not reg.get("data_repair"):
            self.skipTest("registry repair metadata absent")
        self.assertEqual(reg["data_repair"]["candidate_count"], 612)
        self.assertAlmostEqual(reg["data_repair"]["v6_quarterly_high"], 0.2507, places=4)
        self.assertEqual(sum(1 for e in reg["factors"] if e.get("allowed_in_new_research")), 0)
        self.assertEqual(json.loads(wp.read_text(encoding="utf-8"))["active"], [])


if __name__ == "__main__":
    unittest.main()
