import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PaperCashTests(unittest.TestCase):
    def test_cash_overlay(self):
        d = json.loads((ROOT / "reports/paper_cash_v1.json").read_text(encoding="utf-8"))
        self.assertIn("both_0", d["all"])
        self.assertGreater(d["all"]["both_50"]["sharpe"], d["all"]["net"]["sharpe"])
        self.assertGreater(d["2023"]["both_0"]["mdd"], d["2023"]["net"]["mdd"])


if __name__ == "__main__":
    unittest.main()
