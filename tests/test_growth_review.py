import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quantlab.timing.growth_review import actions, attribution, cagr, coverage, intervals, match, stability
from quantlab.timing.growth_signals import observe
from tests.test_growth_book import fixture
from tests.test_growth_signals import panel


class GrowthReviewTests(unittest.TestCase):
    def test_compounding_stability_and_invalid_return(self):
        prices = np.r_[np.ones(250), 1.3, .9]
        self.assertAlmostEqual(cagr(prices - 1), 1.3 * .9 - 1.)
        np.testing.assert_allclose(cagr(np.column_stack([prices - 1., np.zeros_like(prices)])), [.17, 0.])
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2023-01-03", "2025-12-31")
        path = pd.DataFrame(dict(ret=rng.normal(0., .01, len(dates))), index=dates)
        reference = stability(path)
        path.loc["2024", "ret"] *= 10.
        self.assertEqual(stability(path), reference)
        for invalid in ([.1, np.nan], [-1., .01], []):
            with self.assertRaises(ValueError):
                cagr(invalid)

    def test_aggregate_attribution_reconciles_log_wealth(self):
        d, market = panel()
        context = observe(d, market)
        path = pd.DataFrame(dict(ret=market.small, exposure=.5, am_fill=0), index=d.index)
        baseline = path.assign(ret=market.market, exposure=.2)
        report = pd.DataFrame(attribution(path, baseline, context.flags))
        self.assertEqual(set(report.axis), {"state", "style_drift"})
        total = np.log1p(path.ret).sum() - np.log1p(baseline.ret).sum()
        for _, block in report.groupby("axis"):
            self.assertEqual(block.days.sum(), len(path))
            self.assertAlmostEqual(block.sum_log_difference.sum(), total)
            np.testing.assert_allclose(block.mean_exposure_difference, .3)

    def test_post_window_prices_and_nonoverlap_selection_precede_label_availability(self):
        dates = pd.bdate_range("2020-01-02", periods=26)
        price = pd.Series(np.arange(1., 27.), index=dates)
        price.iloc[5] = np.nan
        path = pd.DataFrame(dict(am_fill=0), index=dates)
        path.iloc[[0, 1, 7, 25], 0] = [200, -500, 100, 400]
        path["am_order"] = path.am_fill
        path.loc[dates[12], "am_order"] = 300
        report = pd.DataFrame(actions(path, price))
        buy = report.query("days == 5 and sample == 'disjoint' and side == 'buy'").iloc[0]
        self.assertEqual((buy.orders, buy.priced, buy.hits), (3, 1, 1))
        self.assertEqual((buy.requested, buy.filled, buy.blocked), (4, 3, 1))
        self.assertEqual((buy.censored, buy.quote_missing), (1, 1))
        self.assertTrue(report.orders.eq(report.priced + report.censored + report.quote_missing).all())
        self.assertTrue(report.requested.eq(report.blocked + report.filled).all())
        # The missing first outcome cannot turn the day-1 sale into a non-overlapping event.
        sales = report.query("days == 5 and sample == 'disjoint' and side == 'reduce'").iloc[0]
        self.assertEqual(sales.orders, 0)
        self.assertTrue(np.isnan(sales.hit))
        with self.assertRaises(ValueError):
            list(actions(path.assign(am_order=-path.am_order), price))

    def test_coverage_keeps_restricted_and_missing_days_in_the_denominator(self):
        d, grid = fixture()
        dates = d.index[-10:]
        d.loc[dates[0], "coverage"] = 29
        d.loc[dates[1], "is_st"] = True
        signals = pd.DataFrame(dict(deep=[np.nan] * 3 + [.5] * 7, failure=.55, adaptive=.55), index=dates)
        flags = pd.DataFrame(dict(usable=signals.deep.notna()), index=dates)
        audit = pd.DataFrame(dict(forecasts=[7], fallback_days=[2]))
        ok = coverage(d, grid, signals, flags, audit)
        self.assertEqual((ok["clock_missing"], ok["st_restricted"], ok["insufficient_history"]), (1, 1, 1))
        self.assertEqual((ok["days"], ok["usable"], ok["forecasts"], ok["paired_5d"]), (10, 7, 5, 5))
        with self.assertRaises(ValueError):
            coverage(d, grid, signals, flags, audit.assign(forecasts=6))
        with self.assertRaises(ValueError):
            coverage(d, grid, signals, flags.iloc[:-1], audit)

    def test_same_warning_control_matches_even_with_sparse_normal_days(self):
        dates = pd.bdate_range("2020-01-01", periods=80)
        frozen = pd.Series([.1, .1, .1, .55] * 20, index=dates)
        target = frozen.mask(frozen.eq(.55), .95)

        def replay(weights):
            self.assertTrue(weights[frozen.eq(.1)].eq(.1).all())
            return pd.DataFrame(dict(exposure=weights, ret=np.linspace(-.01, .01, len(weights))), index=dates)

        book = SimpleNamespace(index=dates, replay=replay)
        _, matched = match(book, replay(target), target, "exposure", frozen=frozen)
        self.assertLess(matched["error"], .001)
        self.assertAlmostEqual(matched["level"], .95, delta=.004)

    def test_family_contains_shared_resamples_for_each_benchmark(self):
        rng = np.random.default_rng(10)
        values = rng.normal(0., .01, size=(181, 4))
        frame = pd.DataFrame(values, columns=["failure", "adaptive", "half", "deep"])
        result = intervals(frame, current=frame.columns, reps=199, blocks=(5, 20))
        self.assertTrue((result.family_p >= result.unadjusted).all())
        self.assertEqual(len(result), 2 * 2 * 2 * 3)
        rows = result.query("control == 'failure' and trial == 'adaptive' and metric == 'cagr'")
        np.testing.assert_allclose(rows.delta, cagr(frame.adaptive) - cagr(frame.failure))
        self.assertTrue((rows.total_paths == 4).all())
        with self.assertRaises(ValueError):
            intervals(frame.iloc[::-1], current=frame.columns, reps=99)
