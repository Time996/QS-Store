import math
import unittest

from quantlab.wealth.erp import (
    annualize_volatility,
    compound_return,
    ey_bridge,
    realized_erp,
    spread_bridge,
    stock_bond_spread,
)


class SpreadBridgeTests(unittest.TestCase):
    def test_user_2026_direction_and_rounding(self):
        # Inputs are decimals: E/P +0.34pp, 10Y yield -0.28pp, spread +0.61pp.
        b = spread_bridge(0.0500, 0.0300, 0.0534, 0.0272)
        self.assertAlmostEqual(b["delta_ey"], 0.0034, places=12)
        self.assertAlmostEqual(b["delta_rf"], -0.0028, places=12)
        self.assertAlmostEqual(b["ey_contribution"], 0.0034, places=12)
        self.assertAlmostEqual(b["rf_contribution"], 0.0028, places=12)
        self.assertAlmostEqual(b["delta_spread"], 0.0062, places=12)
        self.assertAlmostEqual(b["bridge_residual"], 0.0, places=12)

    def test_spread_is_simple_difference(self):
        self.assertAlmostEqual(stock_bond_spread(0.06, 0.025), 0.035)


class EarningsYieldBridgeTests(unittest.TestCase):
    def test_exact_price_and_earnings_bridge(self):
        b = ey_bridge(price0=100.0, earnings0=5.0, price1=90.0, earnings1=5.2)
        self.assertAlmostEqual(b["ey0"], 0.05)
        self.assertAlmostEqual(b["ey1"], 5.2 / 90.0)
        self.assertAlmostEqual(b["earnings_effect"], 0.2 / 90.0)
        self.assertAlmostEqual(b["price_effect"], 5.0 * (1 / 90.0 - 1 / 100.0))
        self.assertAlmostEqual(b["bridge_residual"], 0.0, places=12)
        # Price decline is the larger driver in this illustrative example.
        self.assertGreater(b["price_effect"], b["earnings_effect"])

    def test_non_positive_price_rejected(self):
        with self.assertRaises(ValueError):
            ey_bridge(100.0, 5.0, 0.0, 5.2)


class ReturnTests(unittest.TestCase):
    def test_realized_erp_and_compounding(self):
        self.assertAlmostEqual(realized_erp(0.08, 0.02), 0.06)
        self.assertAlmostEqual(compound_return([0.1, -0.1]), -0.01)

    def test_annualized_volatility(self):
        self.assertAlmostEqual(annualize_volatility([0.01, 0.01, 0.01], 252), 0.0)
        self.assertTrue(math.isfinite(annualize_volatility([0.01, -0.01, 0.02], 252)))


if __name__ == "__main__":
    unittest.main()
