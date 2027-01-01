"""Checks for the full-A Alpha158 / announcement factor extension."""
import json
import unittest
from pathlib import Path

import pandas as pd

from quantlab.pipeline.factor_ext import ANN_DEFS, ANN_FEATURES, ALPHA158_NAMES


class FactorExtensionTests(unittest.TestCase):
    def test_factor_counts_and_announcement_definitions(self):
        self.assertEqual(len(ALPHA158_NAMES), 158)
        self.assertEqual(len(set(ALPHA158_NAMES)), 158)
        self.assertEqual(len(ANN_FEATURES), 6)
        self.assertEqual([x["name"] for x in ANN_DEFS], ANN_FEATURES)

    def test_audit_truncation_is_causal(self):
        root = Path(__file__).resolve().parents[1]
        p = root / "reports" / "factor_library_ext_v1.json"
        if not p.exists():
            self.skipTest("factor audit output absent")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["schema"], "factor_library_ext_v1")
        self.assertEqual(d["n_alpha158"], 158)
        self.assertEqual(d["n_announcement"], 6)
        for cutoff, v in d["truncation_audit"]["alpha158"].items():
            self.assertTrue(v["pass"], cutoff)
            self.assertEqual(v["finite_mismatch"], 0, cutoff)
            self.assertEqual(v["max_abs"], 0.0, cutoff)
        for cutoff, v in d["truncation_audit"]["announcement"].items():
            self.assertTrue(v["pass"], cutoff)
            self.assertGreater(v["sample_checked"], 0, cutoff)

    def test_audit_candidates_are_research_only(self):
        root = Path(__file__).resolve().parents[1]
        p = root / "reports" / "factor_library_ext_v1.json"
        if not p.exists():
            self.skipTest("factor audit output absent")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["candidate_count"], 117)
        self.assertEqual(d["subfamily_summary"]["announcement"]["candidates"], 0)
        self.assertEqual(d["subfamily_summary"]["announcement"]["factors"], 6)
        for c in d["candidates"]:
            self.assertNotEqual(c["source"], "announcement_pit_v1")
        ic = pd.read_csv(root / "reports" / "factor_library_ext_ic.csv")
        self.assertEqual(len(ic), 164)
        self.assertEqual(int(ic["candidate"].sum()), 117)

    def test_registry_extension_keeps_whitelist_empty(self):
        root = Path(__file__).resolve().parents[1]
        reg = json.loads((root / "data_lake" / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
        wl = json.loads((root / "data_lake" / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["factor_count"], len(reg["factors"]))
        self.assertGreaterEqual(reg["factor_count"], 923)
        self.assertEqual(wl["active"], [])
        by = {x["id"]: x for x in reg["factors"]}
        for f in ANN_FEATURES:
            self.assertIn(f, by)
            self.assertFalse(by[f]["allowed_in_new_research"])
        q = [x for x in reg["factors"] if x.get("source") == "qlib_alpha158_impl"]
        self.assertEqual(len(q), 158)
        self.assertTrue(all("fullA_ic_mean" in x for x in q))
        self.assertTrue(all(x["allowed_in_new_research"] is False for x in reg["factors"]))
        self.assertEqual(by["Alpha183"]["status"], "banned")

    def test_factor_page_shows_the_extension(self):
        root = Path(__file__).resolve().parents[1]
        p = root / "reports" / "factors.html"
        if not p.exists():
            self.skipTest("factor page absent")
        txt = p.read_text(encoding="utf-8")
        self.assertIn("全 A 因子库扩展", txt)
        self.assertIn("923", txt)
        self.assertIn("117", txt)
        self.assertIn("announcement", txt)


if __name__ == "__main__":
    unittest.main()
