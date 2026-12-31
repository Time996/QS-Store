import unittest

from quantlab.wealth.supply import net_equity_supply, net_supply_ratio, short_balance_ratio, unlock_overhang


class SupplyTests(unittest.TestCase):
    def test_net_equity_supply(self):
        # IPO 100, refinancing 50, net reductions 30, buybacks 20 -> net supply 160.
        self.assertAlmostEqual(net_equity_supply(100, 50, 30, 20), 160)
        self.assertAlmostEqual(net_supply_ratio(160, 10000), 0.016)
        self.assertAlmostEqual(unlock_overhang(250, 10000), 0.025)
        self.assertAlmostEqual(short_balance_ratio(80, 10000), 0.008)

    def test_reductions_or_buybacks_can_reverse_sign(self):
        self.assertLess(net_equity_supply(0, 0, -50, 100), 0)

    def test_invalid_denominators(self):
        with self.assertRaises(ValueError):
            net_supply_ratio(1, 0)
        with self.assertRaises(ValueError):
            unlock_overhang(1, 0)
        with self.assertRaises(ValueError):
            short_balance_ratio(1, 0)


if __name__ == "__main__":
    unittest.main()
