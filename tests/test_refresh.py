import json
import tempfile
import unittest
from pathlib import Path

from quantlab.refresh import freshness, local_dates, write_freshness


class RefreshTests(unittest.TestCase):
    def test_empty_root_reports_missing_dates(self):
        with tempfile.TemporaryDirectory() as td:
            d = local_dates(Path(td))
            self.assertIsNone(d["legacy_prices"])
            self.assertIsNone(d["data_lake_daily"])
        with tempfile.TemporaryDirectory() as td:
            f = freshness("2026-12-31", Path(td), probe=False)
            self.assertEqual(f["expected_date"], "2026-12-31")
            self.assertTrue(all(f["stale"].values()))

    def test_write_freshness_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = write_freshness("2026-12-31", Path(td), probe=False)
            self.assertTrue((Path(td) / "reports" / "data_freshness.json").exists())
            data = json.loads((Path(td) / "reports" / "data_freshness.json").read_text(encoding="utf-8"))
            self.assertEqual(data["expected_date"], "2026-12-31")
            self.assertIn("legacy_prices", data["local"])


if __name__ == "__main__":
    unittest.main()
