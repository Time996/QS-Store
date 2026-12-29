import unittest
import numpy as np
import pandas as pd

from tests.test_timing_trend import base
from quantlab.timing.reversal_check import failed_window, past_channel, rules
from quantlab.timing.reversal_stress import starts, response
from quantlab.timing.trend_filter import history


class ReversalClock(unittest.TestCase):
    def test_five_days_no_extension_without_fresh_event(self):
        phase = pd.Series(["inside"]+["failed_high"]*7+["inside","failed_high","inside"],dtype="string")
        np.testing.assert_array_equal(failed_window(phase),[0,1,1,1,1,1,0,0,0,1,1])

    def test_missing_trades_do_not_erase_previous_lookback(self):
        d = base()
        d.loc[d.index[312],["close","high"]] = 12.
        d.loc[d.index[315],["close","high","low"]] = np.nan
        pd.testing.assert_series_equal(past_channel(d,55,20),history(d).channel,check_names=False)
        self.assertEqual(past_channel(d,55,20).iloc[316],1)
        with self.assertRaises(ValueError):
            past_channel(d,10,20)

    def test_no_compounding_of_two_cuts_or_unfunded_sales(self):
        d = base()
        d.loc[d.index[312],["close","high"]] = 12.
        d.loc[d.index[313],"am_high"] = 13.
        w = pd.Series(.55,index=d.index)
        x = rules(d,w)
        self.assertAlmostEqual(x.both.iloc[313],.11)
        self.assertAlmostEqual(x.failure.iloc[313],.11)
        y = response(w,starts(d,55),5)
        np.testing.assert_allclose(x.failure,y)
        self.assertTrue(x.min().min()>=0)
        self.assertTrue(x.max().max()<=1)

    def test_impact_uses_prior_calendar_and_fixed_budget(self):
        d = base()
        w = pd.Series(.55,index=d.index[100:])
        d.loc[d.index[99],"am_high"] = 12.
        y = response(w,starts(d,55),5,.5)
        self.assertAlmostEqual(y.iloc[0],.055)
        self.assertAlmostEqual(y.iloc[4],.275)
        with self.assertRaises(ValueError):
            response(w,starts(d,55),5,1.01)
