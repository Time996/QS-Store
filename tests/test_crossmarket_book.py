import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.book import Book, Session, fill, last_dates, size_order
from quantlab.crossmarket.attribution import contribution
from quantlab.crossmarket.portfolio import Policy, selection
from quantlab.timing.execution import Assumptions


def day(i=0, n=4):
    a = np.full(n, 10.)
    return Session(pd.Timestamp("2024-01-02")+pd.Timedelta(i, "D"), a.copy(), a.copy(),
                   np.ones(n, bool), np.ones(n, bool), a.copy(), a.copy(), np.ones(n),
                   np.full(n, 5.e8), np.zeros(n, bool), np.zeros(n, bool),
                   np.full(n, 100, dtype=np.int64), 5.)


class BookTests(unittest.TestCase):
    def test_independent_attribution_reconciles_residue_and_loss(self):
        old = np.array([10., 8., 15.])
        base = np.array([[101, 0, 100]])
        ratio = np.array([1.5, 1., 1.])
        q = np.array([[0, 100, 0]])
        expired = np.array([[False, False, True]])
        end, cash, pnl = contribution(base, old, ratio, np.array([7., 9., 14.]), expired,
                                      q, np.array([[0., 850., 0.]]), np.array([[0., 5., 0.]]))
        np.testing.assert_array_equal(end, [[151, 100, 0]])
        np.testing.assert_allclose(cash, [[10/3, -855, 0]])
        np.testing.assert_allclose(pnl, [[47+10/3, 45, -1500]])
        with self.assertRaises(ArithmeticError):
            contribution(base, old, ratio, old, expired, -q, np.zeros_like(q), np.zeros_like(q))

    def test_partial_sell_and_exit_retried(self):
        b = Book(4)
        b.step(day(), {0:.2})
        self.assertEqual(b.shares[0], 200000)
        d = day(1)
        d.sell[0] = False
        b.step(d, {})
        self.assertEqual(b.pending, {0})
        self.assertEqual(b.shares[0], 200000)
        d = day(2)
        d.adv[0] = 5.e7
        b.step(d)
        self.assertEqual(b.shares[0], 150000)
        b.step(day(3))
        self.assertEqual(b.shares.sum(), 0)
        self.assertFalse(b.pending)
        self.assertAlmostEqual(b.cash + b.result().fee.sum(), 1.e7)
        self.assertEqual(b.result().blocked_sell.sum(), 1)

    def test_cannot_double_trade_or_spend_unraised_cash(self):
        b = Book(4)
        b.step(day(), {0:.5, 1:.5})
        with self.assertRaises(ValueError):
            b.step(day(), {})
        d = day(1)
        d.sell[:] = False
        b.step(d, {2:.5, 3:.5})
        self.assertTrue((b.shares[:2] > 0).all())
        self.assertTrue((b.shares[2:] == 0).all())
        self.assertGreaterEqual(b.cash, 0.)
        with self.assertRaises(ValueError):
            b.step(day(2), {1:.4, 2:.7})

    def test_price_clock_and_order_size(self):
        d = day()
        qty = size_order(0, 1.e6, d.signal[0], 200, .3333)
        self.assertEqual(qty, 33200)
        d.execution[0] = 10.20
        planned, fee = fill(qty, 1.e6, 0, d, Assumptions(), 1.)
        self.assertEqual(planned, qty)
        self.assertGreater(fee, 0.)
        d.buy[0] = False
        self.assertEqual(fill(qty, 1.e6, 0, d, Assumptions(), 1.), (0,0.))
        self.assertEqual(size_order(135, 1.e6, np.nan, 100, 0.), -135)

    def test_corporate_action_preserves_nav_and_terminal_marks_zero(self):
        b = Book(4, multiplier=0.)
        b.step(day(), {0:.1})
        d = day(1)
        d.ratio[0] = 1.235678
        d.prior[0] = d.signal[0] = d.mark[0] = 10. / d.ratio[0]
        b.step(d)
        self.assertEqual(b.shares[0], 123567)
        self.assertAlmostEqual(b.previous, 1.e7, places=5)
        terminal = day(2)
        terminal.terminal[0] = True
        terminal.prior[0] = d.prior[0]
        b.step(terminal)
        self.assertEqual(b.shares.sum(), 0)
        self.assertEqual(b.result().writeoffs.sum(), 1)
        self.assertAlmostEqual(b.previous + b.result().lost.sum(), 1.e7, places=5)

    def test_no_future_membership_and_no_hindsight_replacement(self):
        symbols = pd.Index(["SH600001", "SZ002130", "SZ300001"])
        raw = pd.DataFrame(dict(stock_code=["600001", "002130"], out_date=["2022-01-02", "2026-12-11"]))
        dates = last_dates(raw, symbols)
        self.assertEqual(dates[0], np.datetime64("2022-01-02"))
        self.assertTrue(np.isnat(dates[1]) and np.isnat(dates[2]))
        f = pd.DataFrame(dict(sid=[0,1,2], fusion=[.99,.96,.90], blocked=[True,False,False]))
        plan = Policy("test", count=1, retain=2)
        self.assertEqual(selection(f, plan, np.array([0,100,0]), symbols), {1:.99})
        self.assertEqual(selection(f, plan, np.zeros(3), symbols), {0:.99})
        d = day(n=3)
        d.buy[0] = False
        b = Book(3)
        b.step(d, {0:.99})
        self.assertEqual(b.shares.sum(), 0)
        self.assertEqual(b.cash, b.cfg.capital)


if __name__ == "__main__":
    unittest.main()
