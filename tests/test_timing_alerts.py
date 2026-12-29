import unittest

import numpy as np
import pandas as pd

from quantlab.timing.alerts import disjoint, evaluate, score_event, switches
from quantlab.research_review import stationary


class AlertScoring(unittest.TestCase):
    def test_once_per_change_with_prewarm(self):
        w = pd.Series([.25, .36, .41, .5, .5, .35, np.nan, .49, .7])
        np.testing.assert_array_equal(switches(w), [0,0,0,1,0,-1,0,0,1])
        np.testing.assert_array_equal(switches(w).iloc[3:], [1,0,-1,0,0,1])
        with self.assertRaises(ValueError):
            switches(w.iloc[::-1])

    def test_choose_disjoint_before_reading_outcomes(self):
        a = pd.Series([1,-1,0,-1,1,0,1])
        np.testing.assert_array_equal(disjoint(a, 3), [1,0,0,1,0,0,1])
        with self.assertRaises(ValueError):
            disjoint(a, 0)

    def test_miss_and_missing_fill_are_counted_correctly(self):
        r = pd.Series([.03, 0, -.03, .01, np.nan])
        flag = pd.Series([True, True, False, False, True])
        stats = score_event(r, flag, ~flag, 1, stationary(len(r), 2, 29))
        self.assertEqual((stats["signals"], stats["events"], stats["hits"], stats["filled"]), (3,2,1,0))
        self.assertEqual(stats["lift"], 0)
        stats = score_event(r, flag, flag, -1, stationary(len(r),2,29))
        self.assertEqual(stats["rate"], 0)
        self.assertEqual(stats["lift"], -.25)

    def test_all_zero_and_misaligned(self):
        w = pd.Series([.55]*10)
        forward = pd.DataFrame({1:w})
        scores = evaluate(w, forward, w, 59)
        self.assertTrue(scores.rate.isna().all())
        self.assertFalse(scores.events.any())
        with self.assertRaises(ValueError):
            evaluate(w, forward, w.iloc[1:], 59)

    def test_transfer_stops_labels_at_the_vintage_boundary(self):
        from quantlab.timing.alert_transfer import profile
        t = pd.bdate_range("2025-01-01", periods=15)
        d = pd.DataFrame(dict(px606=np.arange(1.,16.),qty606=200.,factor=1.),index=t)
        w = pd.Series([.1,.5,.3,.45,.45,.45,.46,.46,.5,.2,.6,.2,.6,.6,.6], index=t)
        rows = pd.DataFrame(profile(w,d,None,"2025-01-02","000001","test",False))
        restore = rows.query("sample=='all' and signal=='restore'").iloc[0]
        self.assertEqual(restore.events, 2)
        self.assertEqual(restore.hits, 2)
        self.assertEqual(restore.eligible, 9)

    def test_missing_morning_cannot_change_tomorrows_state(self):
        from quantlab.timing.trim_check import actionable
        from quantlab.timing.risk_budget import threshold_signal
        w = pd.Series([.55, .25, .45, .30])
        d = pd.DataFrame(dict(coverage=[30,28,30,30],traded=25,px600=12.,factor=1.,is_st=False))
        valid = actionable(w,d)
        np.testing.assert_allclose(threshold_signal(valid),[.55,np.nan,.55,.10],equal_nan=True)
        np.testing.assert_array_equal(switches(valid),[0,0,0,-1])
        with self.assertRaises(ValueError):
            actionable(w,d.iloc[:-1])
