import unittest

import numpy as np
import pandas as pd

from quantlab.intraday import lob_timing as lob


def grid(n=40):
    stamps = np.arange(n) * 3
    price = np.tile(np.arange(1., 11.) * 100., (n, 1))
    return stamps, 100000 - price, 100000 + price, np.full_like(price, 300), np.full_like(price, 100)


class LobTimingTests(unittest.TestCase):
    def test_trailing_depth_only_and_gaps(self):
        book = grid()
        first = lob.features(book)
        np.testing.assert_allclose(first[0], [.5, .5, 0, 0])
        for values in book[1:]:
            values[11:] = np.nan
        after = lob.features(book)
        np.testing.assert_allclose(first[0], after[0])
        self.assertTrue(np.isnan(after[1:]).all())
        book = grid()
        book[-1][5, -1] = np.nan
        self.assertTrue(np.isnan(lob.features(book)[0]).all())

    def test_fixed_price_refill_and_reversal(self):
        book = grid()
        book[3][1, 0] = 100.
        book[3][2, 0] = 200.
        self.assertAlmostEqual(lob.features(book)[0, 2], 100 * 11 / (11 * 400 - 300))
        book[1][1, 0] -= 10.
        self.assertEqual(lob.features(book)[0, 2], 0.)
        book = grid()
        book[3][8:11] = 100.
        book[4][8:11] = 300.
        self.assertEqual(lob.features(book)[0, 3], 0.)
        book[1][10] += 100.
        np.testing.assert_allclose(lob.features(book)[0], [-.5, 0., 0., -1.])

    def test_no_lookahead_calibration_and_strict_gates(self):
        history = {day: np.ones((10, 4)) for day in lob.TRAIN}
        limits = lob.thresholds(history)
        history[lob.TEST[0]] = np.full((1, 4), 999.)
        with self.assertRaises(ValueError):
            lob.thresholds(history)
        x = np.array([[2, 2, 2, -2], [-2, 1, 2, 2], [2, -2, -2, -1], [0, 2, 2, np.nan]])
        votes = lob.decide(x, limits)
        np.testing.assert_array_equal(votes[:3, -1], [0, 1, -1])
        self.assertTrue(np.isnan(votes[3]).all())

    def test_nonoverlap_and_exact_clock(self):
        book = grid(2400)
        self.assertEqual(lob.positions(book)[-1], 2390)
        self.assertTrue((np.diff(lob.positions(book)) * 3 > 12 + 15).all())
        book[1][16] += 100.
        book[2][16] += 100.
        y = lob.outcomes(book, (90000, 110000), lob.TEST[0], 3)
        np.testing.assert_allclose(y[0], [1., 1., 1., -10.0001, 9.9949])
        self.assertEqual(lob.outcomes(book, (90000, 110000), lob.TEST[0], 12)[0, 0], 0.)

    def test_thin_market_limit_and_missing_label(self):
        bounds = lob.price_bounds("002130", 100500)
        self.assertEqual(bounds, (90500, 110600))
        self.assertEqual(lob.price_bounds("300308", 100000), (80000, 120000))
        book = grid()
        book[4][11, 0] = 99.
        book[2][26, 0] = bounds[1]
        book[1][36, 0] = np.nan
        y = lob.outcomes(book, bounds, lob.TEST[0], 3)
        self.assertFalse(lob.paired(y).any())
        np.testing.assert_equal(y[:, 0], [0., 1., np.nan])

    def test_cash_wait_cost_and_matched_random_schedule(self):
        self.assertAlmostEqual(lob.net_cash(4000000, lob.TEST[0], True), 40000 + 6 + .4)
        self.assertAlmostEqual(lob.net_cash(4000000, lob.TEST[0], False), 40000 - 6 - .4 - 20)
        quotes = np.array([[-1, 1, 1, 5, -5], [1, 1, 1, -5, 5], [0, 1, 1, 0, 0]])
        stats = lob.savings(np.array([-1, 1, 0]), quotes)
        self.assertAlmostEqual(stats["fees_bp"], 5 / 3)
        self.assertAlmostEqual(stats["net_bp"], 4 / 3)
        self.assertAlmostEqual(stats["stress_bp"], 0.)
        self.assertAlmostEqual(stats["random_bp"], -1 / 3)
        self.assertAlmostEqual(stats["excess_bp"], 5 / 3)
        with self.assertRaises(ValueError):
            lob.savings(np.empty(0), quotes[:0])

    def test_direction_coverage_independent_of_future_book_size(self):
        votes = np.tile([-1., 1., 1., -1.], (len(lob.METHODS), 1)).T
        quotes = np.array([[-1, 0, 1, 5, -5], [1, 1, 1, -5, 5], [0, 1, 1, 0, 0], [np.nan, 0, 0, np.nan, 0]])
        row = next(lob.daily(lob.TEST[0], lob.TARGET, votes, quotes, quotes))
        self.assertEqual((row["pairs_n"], row["labeled_n"], row["thin_n"]), (2, 3, 1))
        self.assertEqual((row["buy_signals_n"], row["buy_hits_n"], row["buy_pairs_n"]), (2, 1, 0))
        self.assertEqual((row["sell_hits_n"], row["sell_flat_n"], row["sell_moves_n"]), (1, 1, 1))

    def test_no_labels_for_training_or_reserve_dates(self):
        for day in (lob.TRAIN[-1], "2026-12-21", "2026-12-25"):
            with self.assertRaises(ValueError):
                lob.outcomes(grid(), (0, 1), day, 3)
        with self.assertRaises(ValueError):
            next(lob.books(None, {}, "2026-12-21"))

    def test_daily_peer_summary_and_denominators(self):
        days = pd.MultiIndex.from_product([lob.TEST, lob.CORE, lob.METHODS], names=["date", "ticker", "method"]).to_frame(index=False)
        days["net_bp"] = np.where(days.ticker == "002281", 5., 0.)
        days["excess_bp"] = days.net_bp
        days["grid_n"] = 10
        for side in ("buy", "sell"):
            days[side + "_moves_n"] = 2
            days[side + "_signals_n"] = 3
            days[side + "_hits_n"] = 1
        result = pd.DataFrame(lob.summarize(days))
        other = result[result.ticker == "other5"].iloc[0]
        self.assertEqual((other.net_bp, other.net_low, other.net_high), (1., 1., 1.))
        self.assertEqual((other.grid_n, other.coverage, other.sell_hit), (500, .6, .5))
        self.assertTrue(result[result.ticker == lob.TARGET].net_bp.eq(0).all())

    def test_shared_dates_exactly_once(self):
        days = pd.MultiIndex.from_product([lob.TEST, lob.CORE, lob.METHODS], names=["date", "ticker", "method"]).to_frame(index=False)
        with self.assertRaises(ValueError):
            list(lob.summarize(pd.concat([days.iloc[1:], days.iloc[[-1]]])))
