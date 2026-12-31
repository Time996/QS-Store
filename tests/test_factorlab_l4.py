import unittest

import numpy as np
import pandas as pd

from quantlab.factorlab.l4 import simulate, summarize


class L4PilotTests(unittest.TestCase):
    def test_top_n_basket_costs_and_metrics(self):
        rng = np.random.default_rng(7)
        rows = []
        for date in pd.bdate_range("2020-02-28", periods=4, freq="ME"):
            n = 40
            x = rng.normal(size=n)
            rows.append(pd.DataFrame({
                "date": date,
                "code": [f"sz.{i:06d}" for i in range(n)],
                "industry": ["A" if i % 2 else "B" for i in range(n)],
                "adv20": np.full(n, 1e9),
                "value": x,
                "fwd20": 0.01 + 0.02 * x,
            }))
        panel = pd.concat(rows, ignore_index=True)
        out = simulate(panel, "value", top_n=5, capital=1_000_000.0)
        self.assertEqual(len(out), 4)
        self.assertTrue((out["cost"] > 0).all())
        self.assertTrue((out["net"] < out["gross"]).all())
        self.assertTrue((out["nav"] > 0).all())
        s = summarize(out)
        self.assertEqual(s["months"], 4)
        self.assertIn("annual", s["net"])
        self.assertGreater(s["net"]["total"], 0)
        self.assertIn("y2020_2023", s)


if __name__ == "__main__":
    unittest.main()
