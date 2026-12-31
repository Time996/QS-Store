import unittest

from quantlab.wealth.capital import (
    implied_net_buy,
    long_term_equity_share,
    net_buy_to_m2_increment,
    net_cash_return,
)


class CapitalLiquidityTests(unittest.TestCase):
    def test_stock_and_flow_ratios(self):
        self.assertAlmostEqual(long_term_equity_share(4.25e12, 9.60e13), 4.25e12 / 9.60e13)
        self.assertAlmostEqual(net_buy_to_m2_increment(2.0e11, 2.0e12), 0.10)

    def test_balance_change_is_not_net_buy(self):
        # Market value rises 20% without any net purchase.
        self.assertAlmostEqual(implied_net_buy(1000.0, 1200.0, 0.20), 0.0)
        self.assertAlmostEqual(implied_net_buy(1000.0, 1250.0, 0.20), 50.0)
        self.assertAlmostEqual(implied_net_buy(1000.0, 1150.0, 0.20), -50.0)

    def test_net_cash_return(self):
        self.assertAlmostEqual(net_cash_return(100.0, 30.0, 50.0, 2000.0), 0.04)
        self.assertLess(net_cash_return(0.0, 0.0, 50.0, 2000.0), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            long_term_equity_share(1, 0)
        with self.assertRaises(ValueError):
            net_buy_to_m2_increment(1, 0)
        with self.assertRaises(ValueError):
            net_cash_return(1, 1, 1, 0)
        with self.assertRaises(ValueError):
            implied_net_buy(-1, 1, 0.1)


if __name__ == "__main__":
    unittest.main()
