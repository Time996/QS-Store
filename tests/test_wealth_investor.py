import unittest

import numpy as np
import pandas as pd

from quantlab.wealth.investor import (
    behavior_gap,
    money_weighted_return,
    return_distribution,
    time_weighted_return,
)


class InvestorTests(unittest.TestCase):
    def test_xirr_one_year(self):
        r = money_weighted_return([("2020-01-01", -1000.0), ("2020-12-31", 1100.0)])
        self.assertAlmostEqual(r, 0.10, places=3)

    def test_xirr_multiple_contributions(self):
        flows = [("2020-01-01", -1000.0), ("2020-07-01", -1000.0), ("2021-01-01", 2200.0)]
        r = money_weighted_return(flows)
        t0 = pd.Timestamp(flows[0][0])
        days = [(pd.Timestamp(d) - t0).days / 365.0 for d, _ in flows]
        npv = sum(a / (1 + r) ** t for (_, a), t in zip(flows, days))
        self.assertAlmostEqual(npv, 0.0, places=3)
        self.assertGreater(r, 0.0)

    def test_twr_and_behavior_gap(self):
        self.assertAlmostEqual(time_weighted_return([0.10, -0.10]), -0.01)
        self.assertAlmostEqual(behavior_gap(0.03, 0.05), -0.02)

    def test_return_distribution(self):
        d = return_distribution([0.1, -0.2, 0.05, 0.0])
        self.assertEqual(d["n"], 4)
        self.assertAlmostEqual(d["median"], 0.025)
        self.assertAlmostEqual(d["profit_ratio"], 0.5)

    def test_same_sign_cashflows_rejected(self):
        with self.assertRaises(ValueError):
            money_weighted_return([("2020-01-01", -100.0), ("2020-06-01", -50.0)])


if __name__ == "__main__":
    unittest.main()
