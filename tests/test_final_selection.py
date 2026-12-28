import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FinalSelectionTests(unittest.TestCase):
    def test_selection_and_composite(self):
        s = json.loads((ROOT / "reports/factor_final_selection_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(len(s["representatives"]), 19)
        self.assertEqual(s["train_fdr_pass"], 51)
        self.assertEqual(s["train_candidates"], 43)
        self.assertGreater(s["composite_ic"]["train_2020_2022"]["ic"], 0)
        self.assertGreater(s["composite_ic"]["val_2023"]["ic"], 0)
        c = json.loads((ROOT / "reports/factor_composite_v1.json").read_text(encoding="utf-8"))
        self.assertLess(c["val_2023"]["total_net"], 0)
        self.assertLess(c["all_2023_2026"]["total_net"], 0)

    def test_no_production_whitelist(self):
        w = json.loads((ROOT / "data_lake/factors/factor_whitelist.json").read_text(encoding="utf-8"))
        self.assertEqual(w["active"], [])
        self.assertEqual(len(w.get("research_stage2", [])), 19)


if __name__ == "__main__":
    unittest.main()
