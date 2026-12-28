import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PaperEnhanceTests(unittest.TestCase):
    def test_paper_only_turns_long_positive(self):
        d = json.loads((ROOT / "reports/paper_enhance_v1.json").read_text(encoding="utf-8"))
        v = d["variants"]
        self.assertGreater(v["paper_only"]["long"]["total"], 0)
        self.assertLess(v["19_base"]["long"]["total"], 0)
        self.assertGreater(v["paper_only"]["ls"]["total"], 0)
        self.assertIn("value", d["categories"])


if __name__ == "__main__":
    unittest.main()
