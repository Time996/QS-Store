import unittest

import numpy as np
import pandas as pd

from quantlab.timing.execution import Assumptions
from quantlab.timing.growth_review import actions, cagr
from quantlab.timing.ticket_book import POLICIES, START, TicketBook, reconcile
from quantlab.timing.ticket_review import SIGNALS, intervals, isolated, pooled_actions, same_exposure
from tests.test_growth_book import fixture


class TicketComparisons(unittest.TestCase):
    def test_restore_yesterdays_account_before_producing_same_parent(self):
        d, grid = fixture(amount=100_000_000.)
        book = TicketBook("002130", d, grid, d.index[-3], Assumptions(capital=100_000))
        intent = pd.Series([.20, .20, 0.], index=book.index)
        # The original finishes on day one. The scheduled skip misses all but the initial print.
        grid.quantity[-3, START + 7:START + 10] = 0
        base = book.route(intent, "all")
        real = book.route(intent, "trim")
        anchored = book.route(intent, "trim", anchor=base)
        reconcile(book.route(intent, "all", anchor=base), base)
        np.testing.assert_array_equal(base.am_order, anchored.am_order)
        self.assertNotEqual(real.am_order.iat[1], anchored.am_order.iat[1])
        analysis = isolated(book, intent, "trim", real, base, 1.)
        self.assertEqual(analysis["affected"], 1)
        self.assertEqual(analysis["smaller_fill"], 1)
        self.assertAlmostEqual(analysis["path_log_bp"], analysis["direct_log_bp"] + analysis["subsequent_log_bp"])
        with self.assertRaises(ValueError):
            book.route(intent, "trim", anchor=real)

    def test_matching_is_ex_post_and_preserves_the_same_dates(self):
        d, grid = fixture(amount=100_000_000.)
        book = TicketBook("002130", d, grid, d.index[-4], Assumptions(capital=100_000))
        intent = pd.Series([.55, .10, .55, .10], index=book.index)
        base = book.route(intent, "all", 2.)
        matched = same_exposure(book, intent, base, base, 2.)
        self.assertEqual(matched["level"], .55)
        self.assertEqual(matched["error"], 0.)
        self.assertEqual(matched["excess_cagr"], 0.)
        with self.assertRaises(ValueError):
            same_exposure(book, intent.iloc[:-1], base, base, 2.)

    def test_signal_denominators_include_partial_and_censored_events(self):
        dates = pd.bdate_range("2020-01-02", periods=20)
        price = pd.Series(np.arange(1., 21.), index=dates)
        price.iloc[5] = np.nan
        path = pd.DataFrame(dict(am_order=0, am_fill=0), index=dates)
        path.iloc[[0, 1, 8, 12, 19], 0] = [100, -100, 500, 100, 100]
        path.iloc[[0, 1, 8, 12, 19], 1] = [100, -100, 200, 0, 100]
        rows = [dict(group="other_core", scenario="standard", model="failure", policy="all", **r)
                for r in actions(path, price)]
        pooled = pooled_actions(rows + rows)
        buy = pooled.query("days==5 and side=='buy' and sample=='all'").iloc[0]
        self.assertEqual((buy.requested, buy.filled, buy.blocked), (8, 6, 2))
        self.assertEqual((buy.censored, buy.quote_missing, buy.priced), (2, 2, 2))
        self.assertEqual((buy.hits, buy.hit), (2, 1.))

    def test_each_pair_uses_its_own_baseline_with_common_calendar(self):
        rng = np.random.default_rng(7)
        paths = {(s, p): pd.DataFrame(dict(ret=rng.normal(0., .01, 160))) for s in SIGNALS for p in POLICIES}
        results = pd.DataFrame(intervals(paths, reps=119))
        self.assertEqual(len(results), 8)
        self.assertTrue(results.family_p.ge(results.unadjusted).all())
        for row in results.query("metric=='cagr'").itertuples():
            difference = cagr(paths[row.model, row.policy].ret) - cagr(paths[row.model, "all"].ret)
            self.assertAlmostEqual(row.delta, difference)
        paths["conditional", "one"] = paths["conditional", "one"].iloc[1:]
        with self.assertRaises(ValueError):
            intervals(paths, reps=59)
