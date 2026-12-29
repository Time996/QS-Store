from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.reversals import activity, ages, inference, LOOKBACK, ordered, returns, spread


class ReversalTests(unittest.TestCase):
    def test_publication_after_close_weekend_and_duplicate(self):
        m = SimpleNamespace(dates=pd.bdate_range("2023-04-10", periods=8),
                            symbols=pd.Index(["SH600001","SZ002130"]), shape=(8,2))
        df = pd.DataFrame({"stock_code":["600001","002130","002130","002130","999999"],
                           "pub_date":pd.to_datetime(["2023-04-14","2023-04-15","2023-04-16",
                                                      "2023-04-17","2023-04-11"])})
        days,n = ages(m,df)
        self.assertEqual(n,4)
        np.testing.assert_array_equal(days[:5],-1)
        np.testing.assert_array_equal(days[5:],[[1,1],[2,1],[3,2]])
        np.testing.assert_array_equal(days[:6],ages(m,df.iloc[:3])[0][:6])

    def test_skipped_month_and_today_excluded(self):
        prices=np.arange(1,303,dtype=float)[:,None]
        m=SimpleNamespace(close=prices, factor=np.ones_like(prices))
        x=returns(m,300,[0])
        self.assertAlmostEqual(x["short5"][0],300/295-1)
        self.assertAlmostEqual(x["skip252"][0],280/48-1)
        m.close[300:]=1e5
        m.factor[300:]=1e3
        for k,y in returns(m,300,[0]).items():
            np.testing.assert_array_equal(y,x[k])
        m.close[280:300]*=2
        self.assertEqual(returns(m,300,[0])["skip63"][0],x["skip63"][0])
        with self.assertRaises(ValueError):
            returns(m,252,[0])

    def test_turnover_prior_and_minimum_history(self):
        m=SimpleNamespace(turn=np.tile(np.arange(4,dtype=float),(21,1)))
        m.turn[:6,0]=np.nan
        m.turn[:5,1]=np.nan
        m.turn[20,1]=10000
        np.testing.assert_allclose(activity(m,20,np.arange(4)),[np.nan,1/6,1/2,5/6])
        np.testing.assert_allclose(ordered(np.array([4.,4.,8.,np.nan])),[1/3,1/3,5/6,np.nan])

    def test_direction_and_tied_tail(self):
        x=np.arange(50)
        mask=np.ones(len(x),bool)
        r=spread(x,x*.01,x*0.,mask,-1)
        self.assertAlmostEqual(r["spread"],-.4)
        self.assertAlmostEqual(r["high"]-r["low"],-.4)
        self.assertAlmostEqual(r["neutral"],0)
        self.assertIsNone(spread(x*0,x,x,mask,1))
        self.assertIsNone(spread(x,x,x,x<24,1))

    def test_shared_calendar_simultaneous_bounds(self):
        rng=np.random.default_rng(9)
        d=[]
        for day in pd.date_range("2024-01-02",periods=65,freq="7D"):
            for lag in LOOKBACK:
                groups=["all"]
                if lag.startswith("short"):
                    groups+=["post5","other5","post20","other20","high_turn","low_turn"]
                for group in groups:
                    for h in [5,20]:
                        d.append(dict(date=day,lag=lag,group=group,horizon=h,
                                      spread=rng.normal(),neutral=rng.normal()))
        out=inference(pd.DataFrame(d),trials=199)
        self.assertEqual(len(out),60)
        self.assertTrue(out.adjusted_p.between(1/200,1.).all())
        self.assertTrue((out.sim_lo < out["mean"]).all() and (out.sim_hi>out["mean"]).all())
