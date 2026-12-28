import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LongShortTests(unittest.TestCase):
    def test_diagnostic(self):
        d = json.loads((ROOT / "reports/factor_long_short_v1.json").read_text(encoding="utf-8"))
        a = d["by_period"]["all"]
        self.assertGreater(a["ls_net"]["total"], 0)
        self.assertLess(a["top"]["total"], 0)
        self.assertLess(a["bottom"]["total"], 0)
        self.assertLess(a["bottom"]["total"], a["top"]["total"])


if __name__ == "__main__":
    unittest.main()
