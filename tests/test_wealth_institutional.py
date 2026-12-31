import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from quantlab.wealth.contracts import layer_status, write_status
from quantlab.wealth.institutional import a_h_premium, event_abnormal_spread


class InstitutionalTests(unittest.TestCase):
    def test_ah_premium(self):
        # A = 10 CNY, H = 8 HKD, 1 HKD = 0.90 CNY -> H in CNY = 7.20; premium = 38.89%.
        self.assertAlmostEqual(a_h_premium(10.0, 8.0, 0.90), 10.0 / 7.2 - 1.0)
        with self.assertRaises(ValueError):
            a_h_premium(10.0, 0.0, 0.9)

    def test_abnormal_spread(self):
        self.assertAlmostEqual(event_abnormal_spread(0.03, 0.01), 0.02)


class ContractTests(unittest.TestCase):
    def test_missing_inputs_reported(self):
        with tempfile.TemporaryDirectory() as td:
            st = layer_status(Path(td))
            self.assertEqual(st["market_structure"]["status"], "implemented")
            self.assertEqual(st["erp_institutional"]["status"], "tools_ready_data_missing")
            self.assertEqual(st["investor_returns"]["status"], "tools_ready_data_missing")
            self.assertEqual(st["market_fairness"]["status"], "tools_ready_data_missing")
            self.assertEqual(st["capital_liquidity"]["status"], "tools_ready_data_missing")
            self.assertEqual(st["supply_balance"]["status"], "tools_ready_data_missing")
            self.assertFalse(st["governance"]["alpha_layer"])
            self.assertEqual(len(st["readiness"]["inputs"]), 25)

    def test_ready_inputs_detected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "data_lake" / "wealth" / "cn10y.parquet"
            p.parent.mkdir(parents=True)
            pd.DataFrame({"date": ["2026-01-01"], "yield_10y": [0.02]}).to_parquet(p)
            row = next(r for r in layer_status(Path(td))["readiness"]["inputs"] if r["key"] == "risk_free_10y")
            self.assertEqual(row["status"], "ready")

    def test_status_json_serialisable(self):
        with tempfile.TemporaryDirectory() as td:
            p = write_status(Path(td))
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "wealth_layer_status_v1")
            self.assertFalse(data["governance"]["factor_whitelist_allowed"])


if __name__ == "__main__":
    unittest.main()
