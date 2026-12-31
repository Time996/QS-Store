import unittest

import numpy as np
import pandas as pd

from quantlab.timing.growth_signals import EXPERTS, State, observe, smooth, targets
from quantlab.timing.style import DRIVERS


def panel(n=1000):
    dates = pd.bdate_range("2012-01-02", periods=n, name="date")
    rng = np.random.default_rng(218)
    close = 10 * np.exp(rng.normal(.0004, .015, n).cumsum())
    mark = close * (1 + rng.normal(0, .005, n))
    volume = rng.integers(100_000, 500_000, n)
    d = pd.DataFrame(dict(close=close, low=.98 * close, high=1.02 * close, factor=1., amount=close * volume * 10,
                          px571=mark * .997, px585=mark * 1.003, px600=mark, px606=mark * .999,
                          qty606=volume, is_st=False, coverage=30, traded=28, am_vol=volume,
                          signed_bar_vol=volume * rng.uniform(-1., 1., n), marked_cash=volume * mark,
                          am_high=1.01 * mark, am_low=.99 * mark), index=dates)
    market = pd.DataFrame({k: rng.normal(0, .01, n) for k in DRIVERS}, index=dates)
    market["panic"] = rng.uniform(0., .03, n)
    market["breadth"] = rng.uniform(-1., 1., n)
    return d, market


class DecisionClockTests(unittest.TestCase):
    def test_today_close_market_and_executions_do_not_enter_today(self):
        d, market = panel()
        reference = observe(d, market)
        day = d.index[850]
        d.loc[day:, ["close", "low", "high", "amount", "qty606", "px606"]] *= 5
        d.loc[d.index[851]:, ["px571", "px585", "px600", "am_vol"]] *= 2
        market.loc[day:] *= -3.
        changed = observe(d, market)
        for key in ("context", "experts", "flags"):
            pd.testing.assert_frame_equal(getattr(reference, key).loc[:day], getattr(changed, key).loc[:day],
                                          check_exact=True)
        d.loc[day, "px600"] *= .94
        revised = observe(d, market)
        self.assertNotEqual(reference.context.at[day, "morning"], revised.context.at[day, "morning"])

    def test_equivalent_corporate_action_keeps_signals(self):
        d, market = panel()
        reference = observe(d, market)
        day = d.index[836]
        prices = ["close", "high", "low", "px571", "px585", "px600", "px606", "marked_cash", "am_high", "am_low"]
        d.loc[day:, prices] /= 2.
        d.loc[day:, "factor"] *= 2.
        adjusted = observe(d, market)
        pd.testing.assert_frame_equal(reference.context, adjusted.context)
        pd.testing.assert_frame_equal(reference.experts, adjusted.experts)
        pd.testing.assert_frame_equal(reference.flags, adjusted.flags)

    def test_trend_pullback_breakdown_recovery_and_stale_observation(self):
        d, market = panel()
        seq = np.r_[np.full(850, .001), np.full(60, -.012), np.full(90, .014)]
        price = np.exp(seq.cumsum()) * 5
        d["low"] = .997 * price
        d["close"] = price
        d["px600"] = price
        d.loc[d.index[849], "px600"] = .95 * price[849]
        d.loc[d.index[868], "coverage"] = 28
        state = observe(d, market)
        self.assertTrue(state.flags.pullback.iloc[849])
        self.assertGreater(state.experts.trend.iloc[848], .5)
        self.assertLess(state.experts.reversal.iloc[848], .5)
        self.assertTrue(state.flags.broken.iloc[899])
        self.assertEqual(state.experts.broken.iloc[899], 0.)
        self.assertEqual(state.experts.pullback.iloc[899], .1)
        self.assertFalse(state.flags.broken.iloc[-1])
        self.assertTrue(state.experts.iloc[868].isna().all())
        self.assertTrue((state.experts.loc[state.flags.usable].to_numpy() >= 0).all())
        self.assertTrue((state.experts.loc[state.flags.usable].to_numpy() <= 1).all())
        z = smooth(pd.Series([.5, .95, .2]), pd.Series([True, False, True]))
        np.testing.assert_allclose(z, [.5, np.nan, .4], equal_nan=True)

    def test_observation_clock_must_be_unique_and_complete(self):
        d, market = panel(100)
        for bad in (market.iloc[:-1], market.iloc[::-1]):
            with self.assertRaises(ValueError):
                observe(d, bad)
        with self.assertRaises(ValueError):
            observe(d.iloc[::-1], market.iloc[::-1])

    def test_no_volume_is_neutral_for_log_activity(self):
        d, market = panel(100)
        d.loc[d.index[91:96], "amount"] = 0.
        with np.errstate(divide="raise", invalid="raise"):
            state = observe(d, market)
        self.assertEqual(state.context.amount_change.iloc[96], 0.)
        self.assertTrue(np.isfinite(state.context.to_numpy()).all())

    def test_frozen_veto_survives_overlay_and_missing_signal(self):
        days = pd.bdate_range("2020-01-02", periods=7)
        base = pd.Series([.55, .1, .02, .11, .55, .55, np.nan], index=days)
        fallback = pd.DataFrame(dict(failure=base, boost5=base), index=days)
        allocation = pd.Series([0., 1., .4, .3, .8, 1., np.nan], index=days)
        flags = pd.DataFrame(dict(pullback=[True, True, False, False, False, False, False],
                                  broken=[False, False, True, True, True, False, False],
                                  usable=[True] * 6 + [False]), index=days)
        state = State(pd.DataFrame(index=days), pd.DataFrame(.5, index=days, columns=EXPERTS), flags)
        intents = targets(state, fallback, allocation)
        np.testing.assert_allclose(intents.conditional, [.85, .1, .02, .11, .1, .55, np.nan], equal_nan=True)
        np.testing.assert_allclose(intents.adaptive, [.15, .1, .02, .11, .79, .95, np.nan], equal_nan=True)
        np.testing.assert_allclose(intents.lifted, [.95, .1, .02, .11, .95, .95, np.nan], equal_nan=True)
        for bad in (allocation * 2, allocation.iloc[::-1], allocation.mask(allocation.eq(.8))):
            with self.assertRaises(ValueError):
                targets(state, fallback, bad)
