import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FactorAuditTests(unittest.TestCase):
    def test_audit_report(self):
        d = json.loads((ROOT / "reports/factor_audit_v1.json").read_text(encoding="utf-8"))
        u = d["user_truncation"]
        self.assertGreaterEqual(u["tested"], 100)
        self.assertIn("Alpha183", u["warned"])
        self.assertNotIn("Alpha183", u["passed"])
        self.assertEqual(len(u["passed"]) + len(u["warned"]), u["tested"])

    def test_registry_never_whitelists_audit_sample(self):
        w = json.loads((ROOT / "data_lake/factors/factor_whitelist.json").read_text(encoding="utf-8"))
        self.assertEqual(w["active"], [])
        r = json.loads((ROOT / "data_lake/factors/FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
        self.assertTrue(all(not x["allowed_in_new_research"] for x in r["factors"]))
        by = {x["id"]: x for x in r["factors"]}
        self.assertEqual(by["Alpha183"]["status"], "banned")
        self.assertEqual(by["Alpha42"]["audit_status"], "causal_truncation_sample_pass")


if __name__ == "__main__":
    unittest.main()
