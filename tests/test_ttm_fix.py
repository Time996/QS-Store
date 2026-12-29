"""Regression test for the 2026-12-24 TTM lookahead fix."""
import json
import unittest
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]


CACHE = ROOT / "data_lake/factors/fullA_v2"


@unittest.skipUnless((CACHE/"factor_panel.parquet").exists() or (CACHE/"manifest.json").exists(),
                     "external fullA_v2 archive absent")
class TtmFixTests(unittest.TestCase):
    def test_v2_manifest_and_coverage(self):
        m = json.loads((ROOT / "data_lake/factors/fullA_v2/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m.get("ttm_status"), "fixed")
        p = (ROOT / "data_lake/factors/fullA_v2/factor_panel.parquet").as_posix()
        c = duckdb.connect()
        n = c.execute(f"select count(ep_ttm) from read_parquet('{p}') where date='2026-10-30' and eligible_ic=1").fetchone()[0]
        c.close()
        self.assertGreater(n, 4000, "fullA_v2 EP coverage should be restored after 2026-05 (eligible on 2026-10-30 ~4940)")

    def test_600519_2024q1_ttm_fixed(self):
        p = (ROOT / "data_lake/factors/fullA_v2/factor_panel.parquet").as_posix()
        c = duckdb.connect()
        ep, roe = c.execute(f"select ep_ttm,roe_ttm from read_parquet('{p}') where date='2024-04-25' and code='sh.600519'").fetchone()
        c.close()
        self.assertAlmostEqual(ep, 0.033478, places=5)
        self.assertAlmostEqual(roe, 32.68984, places=3)


if __name__ == "__main__":
    unittest.main()
