import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TcnAbsoluteTests(unittest.TestCase):
    def test_absolute_tcn_result(self):
        d = json.loads((ROOT / "reports/tcn_absolute_v1.json").read_text(encoding="utf-8"))
        self.assertLess(d["daily_direction_acc"], 0.5)
        self.assertLess(d["hs_exposure"]["tcn_bin"]["total"], 0)
        self.assertIn("paper_exposure", d)


if __name__ == "__main__":
    unittest.main()
