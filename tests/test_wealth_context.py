import unittest

import numpy as np
import pandas as pd

from quantlab.wealth.context import attach_context, context_summary, monthly_returns


class ContextTests(unittest.TestCase):
    def setUp(self):
        rows = []
        nav = {"2024-01-30": 1.00, "2024-01-31": 1.02, "2024-02-28": 1.05, "2024-02-29": 1.06, "2024-03-28": 1.01}
        for d, v in nav.items():
            rows.append({"date": d, "factor": "demo", "nav": v})
        self.nav = pd.DataFrame(rows)

    def test_monthly_returns_use_month_end_nav(self):
        m = monthly_returns(self.nav)
        self.assertEqual(m["ym"].tolist(), ["2024-01", "2024-02", "2024-03"])
        self.assertTrue(np.isnan(m.iloc[0]["ret"]))
        self.assertAlmostEqual(m.iloc[1]["ret"], 1.06 / 1.02 - 1)
        self.assertAlmostEqual(m.iloc[2]["ret"], 1.01 / 1.06 - 1)

    def test_attach_and_summarize(self):
        m = monthly_returns(self.nav)
        panel = pd.DataFrame({
            "ym": ["2024-01", "2024-02", "2024-03"],
            "hhi_mcap_state": ["high", "high", "low"],
            "month_cw": [0.01, 0.02, -0.01], "month_ew": [0.0, 0.02, -0.01],
            "month_median": [-0.01, 0.01, -0.02], "month_up_ratio": [0.4, 0.6, 0.3],
            "month_top10_contrib": [0.001, 0.002, -0.001], "month_top10_share": [0.1, 0.1, 0.1],
            "partial": [False, False, False],
        })
        ctx = attach_context(m, panel)
        self.assertAlmostEqual(ctx.iloc[1]["excess_ew"], ctx.iloc[1]["ret"] - 0.02)
        self.assertEqual(ctx.iloc[2]["hhi_mcap_state"], "low")
        s = context_summary(ctx)
        self.assertEqual(set(s["state"]), {"high", "low"})
        high = s[s["state"] == "high"].iloc[0]
        self.assertEqual(high["n"], 1)  # first month has no return
        self.assertAlmostEqual(high["mean_ret"], 1.06 / 1.02 - 1)

    def test_missing_columns_rejected(self):
        with self.assertRaises(KeyError):
            monthly_returns(self.nav.drop(columns=["nav"]))


if __name__ == "__main__":
    unittest.main()
