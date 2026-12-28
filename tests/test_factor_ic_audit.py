import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FactorIcAuditTests(unittest.TestCase):
    def test_batch_ic_report(self):
        d = json.loads((ROOT / "reports/factor_ic_audit_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(d["n_factors"], 141)
        self.assertEqual(d["self_factors"], 32)
        self.assertEqual(d["user_factors"], 109)
        self.assertGreater(d["fdr_pass_count"], 0)
        self.assertLessEqual(d["stage2_candidate_count"], d["fdr_pass_count"])
        by = {x["factor"]: x for x in d["all"]}
        self.assertFalse(by["Alpha183"]["stage2_candidate"])
        self.assertIn("t_stat", by["Alpha42"])

    def test_audit_does_not_whitelist(self):
        w = json.loads((ROOT / "data_lake/factors/factor_whitelist.json").read_text(encoding="utf-8"))
        self.assertEqual(w["active"], [])


if __name__ == "__main__":
    unittest.main()
