import unittest

import numpy as np
import pandas as pd

from quantlab.timing.cost_policy import persistence
from quantlab.timing.dual_clock import AM, DualBook, MorningResponse
from tests.test_timing_dual import setup


class CostPolicyTests(unittest.TestCase):
    def test_direct_fill_exactly_reproduced(self):
        d, g = setup()
        w = np.random.default_rng(23).uniform(.01, .95, 100)
        d["amount"] = 2.e8
        d.loc[d.index[-12], "factor"] *= 1.04
        book = DualBook("002130", d, g, d.index[-100], minutes=10)
        pd.testing.assert_frame_equal(book.run(w, .2), book.run(w, .2, response=MorningResponse()),
                                      check_exact=True)

    def test_unfilled_order_uses_real_inventory(self):
        d, g = setup()
        d["amount"] = 1.e9
        g.quantity[-3, AM+6] = 0.
        book = DualBook("002130", d, g, d.index[-3], minutes=1)
        orders = book.run(.6, np.nan, response=MorningResponse(.5))
        self.assertEqual(orders.am_fill.iloc[0], 0)
        self.assertEqual(orders.am_order.iloc[0], 30000)
        self.assertEqual(orders.am_order.iloc[1], 30000)
        self.assertIn(orders.am_order.iloc[2], [14900, 15000])
        self.assertTrue((orders.am_order % 100 == 0).all())

    def test_buy_buffer_does_not_block_sales_or_forced_exits(self):
        d, g = setup()
        d["amount"] = 1.e9
        conf = MorningResponse(buy_buffer=.04)
        book = DualBook("002130", d, g, d.index[-4])
        path = book.run([.07, .30, .23, 0], np.nan, response=conf)
        self.assertEqual(path.am_order.iloc[0], 0)
        self.assertLess(path.am_order.iloc[2], 0)
        self.assertEqual(path.shares.iloc[-1], 0)
        path = book.run([.7, .7, 0, 0], 0, response=MorningResponse(.5))
        self.assertEqual(path.pm_fill.iloc[0], 0)
        self.assertEqual(path.shares.iloc[2], 0)
        d.loc[d.index[-1], "is_st"] = True
        path = DualBook("002130", d, g, d.index[-2]).run(.7, np.nan, response=MorningResponse(.5))
        self.assertEqual(path.am_order.iloc[1], -path.shares.iloc[0])

    def test_persistence_never_uses_the_next_target(self):
        idx = pd.bdate_range("2001-01-01", periods=300)
        w = pd.Series(np.random.default_rng(11).uniform(.1, .9, len(idx)), index=idx)
        baseline = persistence(w)
        w.iloc[167:] = 0.
        w.iloc[171] = np.nan
        later = persistence(w)
        pd.testing.assert_frame_equal(baseline.iloc[:167], later.iloc[:167])
        self.assertEqual(later.speed.iloc[167], baseline.speed.iloc[167])
        self.assertAlmostEqual(later.aim.iloc[167], 0.)
        self.assertTrue(np.isnan(later.aim.iloc[171]))
        self.assertTrue(later.speed.between(.25, .75).all())
        fixed = persistence(pd.Series(.55, index=idx))
        self.assertTrue(fixed.speed.eq(.5).all())
        self.assertTrue(fixed.aim.eq(.55).all())

    def test_reject_invalid_size_schedule(self):
        d, g = setup()
        book = DualBook("002130", d, g, d.index[-5])
        for conf in (MorningResponse(0.), MorningResponse(1.1), MorningResponse(float("nan")),
                     MorningResponse(buy_buffer=-.03), MorningResponse(pd.Series(.7, index=d.index[:-1]))):
            with self.assertRaises(ValueError):
                book.run(.5, np.nan, response=conf)


if __name__ == "__main__":
    unittest.main()
