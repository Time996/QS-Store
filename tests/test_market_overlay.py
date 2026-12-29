import unittest

import numpy as np
import pandas as pd

from quantlab.timing.market_overlay import action_summary, carry, separate


class MarketOverlayTests(unittest.TestCase):
    def test_discontinuous_clock_and_missing_notice(self):
        dates = pd.bdate_range("2023-01-02", periods=20)
        schedule = dates[[1, 4, 10]]
        obs = pd.DataFrame({"score": [.2, .9]}, index=dates[[1, 10]])
        same = carry(obs, schedule, dates).score
        late = carry(obs, schedule, dates, lag=1).score
        self.assertTrue(np.isnan(same.iloc[0]) and np.isnan(late.iloc[1]))
        self.assertEqual(late.iloc[2], .2)
        self.assertEqual(late.iloc[4], .2)
        self.assertTrue(np.isnan(same.iloc[4]) and np.isnan(late.iloc[5]))
        self.assertEqual(same.iloc[15], .9)
        self.assertTrue(np.isnan(same.iloc[16]) and np.isnan(late.iloc[16]))
        with self.assertRaises(ValueError):
            carry(obs, schedule[:-1], dates)

    def test_no_repeated_trigger_count(self):
        flags = np.array([True, True, False, True, True, False, True])
        np.testing.assert_array_equal(np.flatnonzero(separate(flags, 3)), [0, 3, 6])
        with self.assertRaises(ValueError):
            separate(flags, 0)

    def test_direction_and_last_unmatured_action(self):
        dates = pd.bdate_range("2024-04-02", periods=15)
        p = pd.Series(np.arange(15.)+2, index=dates)
        paths = pd.DataFrame(dict(model="test", turnover=.2, am_fill=[100, -100, 100]*5), index=dates)
        out = action_summary(paths, p)
        buy = out.query("action=='increase' and horizon==5 and not disjoint").iloc[0]
        sell = out.query("action=='decrease' and horizon==5 and not disjoint").iloc[0]
        self.assertEqual(buy.accuracy, 1.)
        self.assertEqual(sell.accuracy, 0.)
        self.assertLess(buy.n, buy.selected)
        self.assertEqual(out[out.horizon == 20].n.sum(), 0)


if __name__ == "__main__":
    unittest.main()
