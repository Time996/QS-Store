import unittest
import numpy as np
import pandas as pd
from quantlab.daily_walk import forecasts, simulate, OUT


class WalkTest(unittest.TestCase):
    def test_no_future(self):
        dates=pd.bdate_range('2016-01-01','2021-12-31')
        rng=np.random.default_rng(1)
        d=pd.DataFrame(dict(px=np.exp(rng.normal(0,.01,len(dates)).cumsum()),
                            amount=rng.uniform(1,2,len(dates))),index=dates)
        before=forecasts(d)
        d.loc['2021-01-01':,'px']*=2
        pd.testing.assert_series_equal(before.loc['2020'],forecasts(d).loc['2020'])
        self.assertTrue(before.loc['2020'].notna().all())

    def test_books(self):
        nav,_,blocked,turn=simulate(pd.Series([10,11,11,10]),[True]*4,[.098]*4,
                                     [np.nan,.8,.5,.5],10)
        self.assertEqual(blocked,1)
        self.assertAlmostEqual(nav[2],.9995)
        self.assertGreater(turn,.5)

    def test_frozen_windows(self):
        rows=pd.read_csv(OUT/'signals.csv')
        self.assertTrue(((rows.signal<rows.entry)&(rows.entry<rows.exit)).all())
        self.assertLessEqual(rows.exit.max(),'2026-12-10')
        self.assertEqual(rows.code.nunique(),6)
