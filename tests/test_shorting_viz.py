import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ShortingVizTests(unittest.TestCase):
    def test_page_contains_core_evidence(self):
        p = ROOT / "reports/shorting_structure.html"
        self.assertTrue(p.exists())
        t = p.read_text(encoding="utf-8")
        for s in ["做空生态图", "IF / IC / IM", "买篮子除目标", "197.91", "80.26", "合成单股空头"]:
            self.assertIn(s, t)


if __name__ == "__main__":
    unittest.main()
