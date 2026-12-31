import unittest

import numpy as np
import pandas as pd

from quantlab.factorlab.l4_review import block_bootstrap, calendar_returns, fee_stress


class L4ReviewTests(unittest.TestCase):
    def test_calendar_returns_use_initial_capital(self):
        idx = pd.to_datetime(["2020-06-01", "2020-12-31", "2021-12-31"])
        nav = pd.Series([1.1, 1.2, 1.32], index=idx)
        got = calendar_returns(nav)
        self.assertAlmostEqual(got.loc[2020], 0.2)
        self.assertAlmostEqual(got.loc[2021], 0.1)

    def test_block_bootstrap_is_deterministic(self):
        x = np.array([0.01, 0.02, -0.01, 0.03, 0.0, 0.01] * 4)
        a = block_bootstrap(x, block=6, reps=200, seed=19)
        b = block_bootstrap(x, block=6, reps=200, seed=19)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["mean"], float(x.mean()))
        self.assertLessEqual(a["lo"], a["mean"])
        self.assertGreaterEqual(a["hi"], a["mean"])

    def test_fee_stress_has_required_scenarios(self):
        nav = pd.Series([1.0, 1.01, 1.02, 1.03])
        fees = pd.Series([0.0, 100.0, 200.0, 300.0])
        got = fee_stress(nav, fees, capital=10000.0)
        self.assertEqual(set(got), {"1", "2", "3"})
        self.assertLess(got["2"]["annual"], got["1"]["annual"])
        self.assertLess(got["3"]["annual"], got["2"]["annual"])


if __name__ == "__main__":
    unittest.main()
