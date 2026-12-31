import unittest

import numpy as np
import pandas as pd

from quantlab.timing.execution import Assumptions
from quantlab.timing.ticket_book import BREAK_EVEN, START, WIDTH, TicketBook, choose, prior_capacity, reconcile
from quantlab.timing.ticket_review import compare
from tests.test_growth_book import fixture

ALL = (1 << WIDTH) - 1


class PreplannedTickets(unittest.TestCase):
    def test_estimates_use_only_the_previous_twenty_same_minutes(self):
        d, grid = fixture()
        grid.quantity[:9, START] = 1_000_000.
        grid.flag[:, START + 1] = 4
        grid.flag[:, START + 2] = 32
        grid.quantity[:, START + 3] = np.nan
        grid.price[:, START + 4] = np.nan
        before = prior_capacity(grid, .05)
        self.assertTrue(np.isnan(before[:20]).all())
        np.testing.assert_array_equal(before[-1, :5], [500, 400, 0, 0, 0])
        grid.quantity[-2:] = 60_000_000.
        grid.price[-2:] = 11.
        grid.flag[-2:] = 0
        after = prior_capacity(grid, .05)
        np.testing.assert_array_equal(after[:-1], before[:-1])
        with self.assertRaises(ValueError):
            prior_capacity(grid, 1.01)

    def test_sorted_minute_removal_keeps_original_parent_covered(self):
        forecast = np.array([500, 100, 2000, 100, 200, 1000, 2000, 3000, 300, 1000])
        enabled = choose(-9400, 20., forecast, "trim")
        np.testing.assert_array_equal(np.flatnonzero(~enabled), [1, 3, 4, 8])
        self.assertGreaterEqual(forecast[enabled].sum(), 9400)
        np.testing.assert_array_equal(np.flatnonzero(~choose(9400, 20., forecast, "one")), [1])
        self.assertTrue(choose(11000, 20., forecast, "trim").all())
        self.assertTrue(choose(2000, 20., forecast, "trim", protected=True).all())
        self.assertTrue(choose(1000, 20., np.full(WIDTH, np.nan), "trim").all())
        with self.assertRaises(ValueError):
            choose(400, 10., forecast, "optimized")

    def test_threshold_and_small_parent_use_the_ten_oclock_quote(self):
        self.assertAlmostEqual(BREAK_EVEN, 33_333.333333333336)
        forecast = np.full(WIDTH, 4000.)
        self.assertTrue(choose(4000, 10., forecast, "trim").all())
        # Even a large slot can only fill the original 100-share parent.
        np.testing.assert_array_equal(np.flatnonzero(choose(100, 10., forecast, "trim")), [0, 9])
        with self.assertRaises(ValueError):
            choose(100, 10., np.full(WIDTH, 95.), "trim")
        with self.assertRaises(ValueError):
            choose(100, np.nan, forecast, "trim")

    def test_future_prints_cannot_change_issuance_and_no_substitution(self):
        d, grid = fixture(amount=100_000_000.)
        dates = d.index[-1:]
        target = pd.Series(.2, index=dates)
        cfg = Assumptions(capital=100_000)
        planned = TicketBook("002130", d, grid, dates[0], cfg).route(target, "trim")
        grid.quantity[-1, START] = 0
        grid.quantity[-1, START + 1:START + 7] = 1_000_000.
        grid.flag[-1, START + 7:START + WIDTH] = 32
        altered = TicketBook("002130", d, grid, dates[0], cfg).route(target, "trim")
        self.assertEqual(planned["mask"].iat[0], altered["mask"].iat[0])
        self.assertEqual(planned.am_order.iat[0], altered.am_order.iat[0])
        self.assertEqual(planned.am_fill.iat[0], 2000)
        self.assertEqual(altered.am_fill.iat[0], 0)
        self.assertEqual(altered.removed.iat[0], 6)

    def test_all_minutes_reconcile_while_larger_terminal_print_reduces_minimums(self):
        d, grid = fixture(amount=100_000_000.)
        grid.quantity[:, START + 9] = 40_000
        book = TicketBook("002130", d, grid, d.index[-2], Assumptions(capital=100_000))
        target = pd.Series([.2, 0.], index=book.index)
        base, trim = (book.route(target, key) for key in ("all", "trim"))
        reconcile(base, book.replay(target))
        self.assertEqual(trim["mask"].iat[1], ALL)
        self.assertEqual(trim.fills.iat[0], 2)
        self.assertEqual(base.fills.iat[0], 4)
        self.assertEqual(trim.minima.iat[0], 2)
        self.assertGreater(base.floor_cost.sum(), trim.floor_cost.sum())
        np.testing.assert_array_equal(base.am_fill, trim.am_fill)
        np.testing.assert_array_equal(trim.sellable, [0, 0])
        effect = compare(trim, base)
        self.assertGreater(effect["floor_saved_bp"], 0.)
        self.assertAlmostEqual(effect["gross_delta_bp"], 0., places=7)
        self.assertAlmostEqual(effect["delta_log_bp"], effect["floor_saved_bp"] + effect["other_saved_bp"], places=7)
        with self.assertRaises(ValueError):
            reconcile(trim, base)

    def test_required_st_sale_full_coverage_and_stress_floor(self):
        d, grid = fixture(amount=100_000_000.)
        d.loc[d.index[-1], "is_st"] = True
        book = TicketBook("002130", d, grid, d.index[-2], Assumptions(capital=100_000))
        intent = pd.Series(.2, index=book.index)
        path = book.route(intent, "trim", 2.)
        np.testing.assert_array_equal(path.am_fill, [2000, -2000])
        self.assertEqual(path["mask"].iat[1], ALL)
        self.assertEqual(path.shares.iat[-1], 0)
        np.testing.assert_allclose(path.floor_cost, 2 * book.route(intent, "trim").floor_cost)
        with self.assertRaises(ValueError):
            book.route(intent.iloc[:-1], "trim")
        with self.assertRaises(ValueError):
            book.route(intent, "trim", -1.)
