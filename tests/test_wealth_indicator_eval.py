import unittest

import numpy as np
import pandas as pd

from quantlab.wealth.indicator_eval import (
    _bh,
    add_breadth_state,
    factor_ic_by_state,
    state_indicator_ic,
    strategy_returns_by_state,
)


class IndicatorEvalTests(unittest.TestCase):
    def setUp(self):
        self.panel = pd.DataFrame({
            "ym": ["2024-01", "2024-02", "2024-03", "2024-04"],
            "hhi_mcap_state": ["low", "high", "high", "mid"],
            "hhi_amt20_state": ["low", "high", "mid", "high"],
            "month_cw": [0.01, 0.02, -0.01, 0.0], "month_ew": [0.02, 0.01, 0.0, 0.01],
            "month_median": [0.0, -0.01, -0.02, 0.0], "month_up_ratio": [0.6, 0.4, 0.3, 0.5],
            "month_top10_contrib": [0.0, 0.0, 0.0, 0.0], "month_top10_share": [0.01, 0.0, 0.0, 0.0],
            "partial": [False] * 4,
            "hhi_mcap": [0.025, 0.03, 0.035, 0.032], "hhi_amt20": [0.02, 0.03, 0.025, 0.028],
            "hhi_mcap_d1": [0.01, 0.02, 0.03, -0.01], "hhi_mcap_d3": [0.01, 0.02, 0.03, -0.01],
            "hhi_amt20_d1": [0.01, 0.02, 0.01, 0.01], "hhi_amt20_d3": [0.01, 0.02, 0.01, 0.01],
            "fwd1m_ew_minus_cw": [0.01, -0.01, 0.01, -0.01], "fwd1m_upratio": [0.5, 0.4, 0.6, 0.45],
            "fwd3m_ew_minus_cw": [0.02, 0.0, 0.01, 0.0], "fwd3m_upratio": [0.5, 0.45, 0.5, 0.5],
            "fwd6m_ew_minus_cw": [0.03, 0.01, 0.02, 0.0],
        })
        self.pit = pd.DataFrame({
            "date": ["2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30"] * 2,
            "factor": ["value"] * 4 + ["quality"] * 4,
            "ic_neutral": [0.05, 0.02, -0.01, 0.03, 0.01, 0.00, 0.03, -0.02],
        })

    def test_breadth_state(self):
        d = add_breadth_state(self.panel)
        self.assertEqual(d["breadth_state"].tolist(), ["broad", "narrow", "broad", "broad"])

    def test_factor_ic_by_state(self):
        out = factor_ic_by_state(self.pit, self.panel)
        row = out[(out["state_dim"] == "hhi_mcap_state") & (out["factor"] == "value") & (out["state"] == "high")].iloc[0]
        self.assertEqual(row["n"], 2)
        self.assertAlmostEqual(row["mean_ic_neutral"], 0.005)
        self.assertIn("state_dim", out.columns)

    def test_state_indicator_ic_and_bh(self):
        out = state_indicator_ic(self.panel, indicators=("hhi_mcap", "hhi_mcap_d3"),
                                 outcomes=("fwd1m_ew_minus_cw", "fwd3m_ew_minus_cw"), min_n=4)
        self.assertEqual(len(out), 4)
        self.assertTrue(out["p_bh"].between(0, 1).all())
        # BH adjusted p-values cannot be smaller than raw p-values.
        self.assertTrue((out["p_bh"] >= out["p_value"] - 1e-12).all())

    def test_bh_preserves_nan(self):
        q = _bh([0.01, 0.04, float("nan"), 0.03])
        self.assertTrue(np.isnan(q[2]))
        self.assertTrue(all(0 <= x <= 1 for x in q if not np.isnan(x)))

    def test_strategy_returns_by_state(self):
        rows = []
        nav = {"2024-01-31": 1.0, "2024-02-29": 1.05, "2024-03-29": 1.0, "2024-04-30": 1.02}
        for d, v in nav.items():
            rows.append({"date": d, "factor": "demo", "nav": v})
        out = strategy_returns_by_state(pd.DataFrame(rows), self.panel)
        self.assertIn("hhi_mcap_state", set(out["state_dim"]))
        self.assertIn("breadth_state", set(out["state_dim"]))
        self.assertTrue((out["n"].fillna(0) <= 2).all())


if __name__ == "__main__":
    unittest.main()
