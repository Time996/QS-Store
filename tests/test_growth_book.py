import unittest

import numpy as np
import pandas as pd

from quantlab.timing.dual_clock import AM, DualBook, MinuteGrid
from quantlab.timing.execution import Assumptions
from quantlab.timing.growth_book import GrowthBook, parity
from quantlab.timing.growth_review import match, prices, stats


def fixture(end="2022-04-29", periods=30, amount=1_300_000., volume=10_000.):
    dates = pd.bdate_range(end=end, periods=periods, name="date")
    prices = np.full((periods, 241), 10.)
    sizes = np.full_like(prices, volume)
    grid = MinuteGrid(prices, sizes, np.zeros_like(prices), prices.copy(), prices.copy(), dates)
    daily = pd.DataFrame(dict(factor=1., close=10., amount=amount, is_st=False, coverage=30, traded=30, px600=10.),
                         index=dates)
    return daily, grid


class GrowthLedgerTests(unittest.TestCase):
    def test_old_tickets_are_bit_exact_even_when_partial(self):
        d, grid = fixture()
        first = d.index[-5]
        intent = pd.Series([.55, np.nan, .1, 0., .2], index=d.index[-5:])
        before = DualBook("002130", d, grid, first, minutes=10).run(intent, np.nan)
        new = GrowthBook("002130", d, grid, first, minutes=10)
        check = parity(new, before.assign(model="frozen"), intent.rename("frozen").to_frame())
        self.assertEqual(check.max_abs_return_error.iloc[0], 0.)
        tampered = before.assign(model="frozen")
        tampered.iloc[0, tampered.columns.get_loc("am_order")] -= 100
        with self.assertRaises(ValueError):
            parity(new, tampered, intent.rename("frozen").to_frame())

    def test_daily_and_minute_caps_child_commissions_and_parent_inventory(self):
        d, grid = fixture()
        book = GrowthBook("002130", d, grid, d.index[-2], minutes=10)
        day = book.replay([1., 0.])
        # 5% of 10,000 shares per minute. ADV budget buys 500 + 500 + 300 and stops.
        np.testing.assert_array_equal(day.am_fill, [1300, -1300])
        np.testing.assert_array_equal(day.fills, [3, 3])
        np.testing.assert_array_equal(day.minima, [3, 3])
        np.testing.assert_array_equal(day.initial, [0, 1300])
        np.testing.assert_array_equal(day.sellable, [0, 0])
        np.testing.assert_array_equal(day.commission, [15., 15.])
        np.testing.assert_allclose(day.transfer, [.26, .13])
        np.testing.assert_allclose(day.stamp, [0., 13.])
        np.testing.assert_allclose(day.slippage, [6.5, 6.5])
        impact = (10000 * np.sqrt(5000 / 1_300_000) + 3000 * np.sqrt(3000 / 1_300_000)) * .002
        np.testing.assert_allclose(day.impact, impact)
        self.assertAlmostEqual(day.cash.iloc[-1], 1_000_000. - day.fee.sum())
        self.assertEqual(stats(day)["partial"], 1)
        self.assertEqual(stats(day)["orders"], 2)
        doubled = book.replay([1., 0.], multiplier=2.)
        np.testing.assert_allclose(doubled.fee, 2. * day.fee)

    def test_stamp_cutover_is_sell_only(self):
        d, grid = fixture(end="2023-08-28", amount=100_000_000., volume=40_000.)
        grid.quantity[-2:] = 20_000.
        book = GrowthBook("002130", d, grid, d.index[-3], minutes=1)
        day = book.replay([1., 0., 0.])
        np.testing.assert_array_equal(day.am_fill, [2000, -1000, -1000])
        np.testing.assert_allclose(day.stamp, [0., 10., 5.])
        np.testing.assert_allclose(day.transfer, [.2, .1, .1])
        self.assertAlmostEqual(day.nav.iloc[-1], 1. - day.fee.sum() / 1_000_000.)

    def test_limits_flags_missing_minutes_st_and_rounded_sizes(self):
        d, grid = fixture(amount=100_000_000.)
        d.iloc[-1, d.columns.get_loc("is_st")] = True
        d.iloc[-2, d.columns.get_loc("coverage")] = 29
        window = slice(AM + 6, AM + 16)
        grid.flag[-3, window] = [1, 32, 4, 0, 0, 1, 1, 1, 1, 0]
        grid.price[-3, AM + 9] = 11.
        grid.quantity[-3, AM + 10] = np.nan
        grid.quantity[-3, AM + 16] = 1_000_000.
        path = GrowthBook("002130", d, grid, d.index[-3], minutes=10).replay(1.)
        np.testing.assert_array_equal(path.am_fill, [900, 0, -900])
        np.testing.assert_array_equal(path.fills, [2, 0, 2])
        self.assertEqual(path.am_order.iloc[1], 0)
        self.assertTrue((path.cash >= 0).all())
        self.assertTrue(prices(d, grid).notna().all())
        grid.flag[-3, AM + 15] = 32
        self.assertTrue(np.isnan(prices(d, grid).iloc[-3]))

    def test_full_target_respects_cash_and_reinvested_odd_lot_exits(self):
        d, grid = fixture(amount=1_000_000_000., volume=2_000_000.)
        d.iloc[-1, d.columns.get_loc("factor")] = 1.0101
        cfg = Assumptions(capital=100_000)
        book = GrowthBook("002130", d, grid, d.index[-2], minutes=10, cfg=cfg)
        path = book.replay([1., 0.])
        np.testing.assert_array_equal(path.am_fill, [9900, -9999])
        self.assertTrue((path.cash >= 0).all())
        self.assertEqual(path.shares.iloc[-1], 0)
        self.assertAlmostEqual(path.commission.iloc[0], 14.85)

    def test_lookahead_rejection_and_invalid_values(self):
        d, grid = fixture()
        book = GrowthBook("002130", d, grid, d.index[-3], minutes=10)
        for weight in (1.1, -.1, np.inf, pd.Series([.1], index=d.index[-1:])):
            with self.assertRaises(ValueError):
                book.replay(weight)
        with self.assertRaises(ValueError):
            book.replay(.5, multiplier=np.nan)
        with self.assertRaises(ValueError):
            GrowthBook("002130", d, grid, "2027-01-01", minutes=10)
        path = book.replay(.5)
        with self.assertRaises(ValueError):
            match(book, path, pd.Series(.5, index=book.index), "returns")
        same, detail = match(book, path, pd.Series(.5, index=book.index), "exposure")
        self.assertAlmostEqual((same.exposure - path.exposure).mean(), detail["achieved"] - detail["desired"])
