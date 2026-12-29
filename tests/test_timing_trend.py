import unittest

import numpy as np
import pandas as pd

from quantlab.timing.price_events import classify, study
from quantlab.timing.trend_filter import history, targets
from tests.test_net_timing import sample


def base():
    d,_ = sample(360)
    d[["px600","close","px606"]] = 10.
    d[["high","am_high"]] = 11.
    d[["low","am_low"]] = 9.
    return d


class TrendClock(unittest.TestCase):
    def test_channel_goes_live_after_close_and_keeps_state(self):
        d = base()
        k = d.index
        d.loc[k[310],["high","close"]] = 12.
        d.loc[k[320],["low","close"]] = 8.
        h = history(d)
        self.assertEqual(h.channel.iloc[310],0)
        self.assertTrue(h.channel.iloc[311:321].eq(1).all())
        self.assertEqual(h.channel.iloc[321],0)
        self.assertEqual(h.momentum.iloc[311],1.)
        self.assertEqual(h.ma200.iloc[311],1.)
        self.assertEqual(h.trend.iloc[311],1.)

    def test_all_close_inputs_arrive_on_the_following_day(self):
        d,_ = sample(380)
        h = history(d)
        d.loc[d.index[310]:,["low","close","high"]] *= 1.6
        pd.testing.assert_frame_equal(history(d).iloc[:311],h.iloc[:311])
        with self.assertRaises(ValueError):
            history(d.iloc[::-1])

    def test_missing_morning_blocks_trades(self):
        d = base()
        w = pd.Series(.8,index=d.index)
        d.loc[d.index[310],"coverage"] = 2
        a = targets(d,w,w)
        self.assertTrue(a.iloc[310].isna().all())
        self.assertTrue(((a<=1)|(a.isna())).all().all())
        with self.assertRaises(ValueError):
            targets(d,w,w.iloc[1:])


class PathLabels(unittest.TestCase):
    def test_touches_both_and_missing(self):
        d = base()
        t = d.index[-1]
        self.assertEqual(classify(d).loc[t],"inside")
        d.loc[t,["am_high","px600"]] = [12.,11.5]
        self.assertEqual(classify(d).loc[t],"breakout")
        d.loc[t,"px600"] = 10.
        self.assertEqual(classify(d).loc[t],"failed_high")
        d.loc[t,"am_low"] = 8.
        self.assertEqual(classify(d).loc[t],"both")
        d.loc[t,["am_high","px600"]] = [10.,8.9]
        self.assertEqual(classify(d).loc[t],"breakdown")
        d.loc[t,"px600"] = 10.
        self.assertEqual(classify(d).loc[t],"recovery")
        d.loc[t,"coverage"] = 15
        self.assertTrue(pd.isna(classify(d).loc[t]))

    def test_previous_break_and_future_causality(self):
        d = base()
        t = d.index[270]
        d.loc[d.index[269],"high"] = 11.2
        a = classify(d)
        self.assertEqual(a.loc[t],"failed_high")
        d.loc[t:,["high","low","close","px606"]] = 90.
        pd.testing.assert_series_equal(classify(d).loc[:t],a.loc[:t])

    def test_forward_path_and_one_trigger(self):
        d = base()
        d.loc[d.index[270:273],"am_high"] = 12.
        d.loc[d.index[271],"px606"] = 11.
        d.loc[d.index[275],"px606"] = 9.
        d.loc[d.index[-1],"am_high"] = 12.
        out = pd.DataFrame(study(d,"2017-01-01","2019-01-01","test","002130"))
        event = out.query("phase=='failed_high' and sample=='event'").iloc[0]
        self.assertEqual(event.events,1)
        self.assertEqual(event.hits,1)
        self.assertAlmostEqual(event.mean_adverse,-.10)
        self.assertAlmostEqual(event.mean_favorable,.10)
        self.assertAlmostEqual(event.raw_return,-.10)
