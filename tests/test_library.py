from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class LibraryRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = json.loads((ROOT / "reports" / "library.json").read_text(encoding="utf-8"))

    def test_registry_counts_and_codes(self) -> None:
        meta = self.payload["meta"]
        self.assertEqual(meta["n_factors"], 219)
        self.assertEqual(meta["n_builtin_factors"], 23)
        self.assertEqual(meta["n_formulaic_factors"], 22)
        self.assertEqual(meta["n_alpha158_factors"], 158)
        self.assertEqual(meta["n_classic_factors"], 16)
        self.assertEqual(meta["n_families"], 9)
        self.assertEqual(meta["n_literature"], 22)
        self.assertEqual(meta["n_strategies"], 5)
        codes = {f["code"] for f in self.payload["factors"]}
        self.assertIn("F101", codes)
        self.assertIn("WQ101", codes)
        self.assertIn("Q158-001", codes)
        self.assertIn("Q158-158", codes)
        self.assertIn("LIT-01", codes)
        self.assertEqual(sum(1 for f in self.payload["factors"] if f["family"] == "formulaic"), 22)
        self.assertEqual(sum(1 for f in self.payload["factors"] if f["family"] == "alpha158"), 158)
        self.assertEqual(sum(1 for f in self.payload["factors"] if f["family"] == "classic"), 16)

    def test_weights_and_candidate_status(self) -> None:
        builtin = [f for f in self.payload["factors"] if f["family"] not in ("formulaic", "alpha158", "classic")]
        alpha = [f for f in self.payload["factors"] if f["family"] == "formulaic"]
        alpha158 = [f for f in self.payload["factors"] if f["family"] == "alpha158"]
        classic = [f for f in self.payload["factors"] if f["family"] == "classic"]
        self.assertTrue(any(f["core_stock_pct"] > 0 for f in builtin))
        self.assertTrue(all(f["core_stock_pct"] == 0 and f["fullmarket_stock_pct"] == 0 for f in alpha + alpha158 + classic))
        self.assertTrue(all("候选" in f["status"] for f in alpha))
        self.assertTrue(all("候选" in f["status"] for f in alpha158))
        self.assertTrue(all("候选" in f["status"] for f in classic))
        self.assertTrue(all(f["ic_stock"] is not None and f["ic_etf"] is not None for f in alpha))
        self.assertEqual(len(alpha158), 158)
        self.assertTrue(all(f["ic_stock"] is not None for f in alpha158))
        self.assertTrue(all(f["ic_stock"] is not None for f in classic))

    def test_literature_registry(self) -> None:
        literature = self.payload["literature"]
        self.assertEqual(len(literature), 22)
        ids = {x["id"] for x in literature}
        for required in ("ff1993", "ff2015", "jt1993", "sloan1996", "amihud2002", "kakushadze2016", "qlib2020", "harvey2016"):
            self.assertIn(required, ids)
        all_factor_lit = {lid for f in self.payload["factors"] for lid in (f.get("literature_ids") or [])}
        self.assertTrue(all_factor_lit.issubset(ids))
        self.assertIn("qlib2020", all_factor_lit)

    def test_strategy_catalog_has_expected_entries(self) -> None:
        ids = {s["id"] for s in self.payload["strategies"]}
        self.assertEqual(
            ids,
            {"etf_rotation", "stock_multifactor", "fullmarket_scan", "reference_strategy", "reference_pit_adjustment"},
        )


if __name__ == "__main__":
    unittest.main()
