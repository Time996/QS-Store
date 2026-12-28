import unittest
import duckdb
import numpy as np
import pandas as pd

from quantlab.discovery import five_minute_features, rebalance, simulate, research
from quantlab.rank_ic import daily_ic, summarize


class DiscoveryTests(unittest.TestCase):
    def test_paired_ranks_and_constant(self):
        with duckdb.connect() as db:
            db.execute("""create table base as select * from (values
                ('2024',1,2),('2024',1,1),('2024',2,4),('2024',NULL,3),
                ('2025',1,1),('2025',1,2),('2025',1,3)) t(date,x,fwd_t1)""")
            d = daily_ic(db, "x", 3)
            self.assertEqual(len(d), 1)
            self.assertAlmostEqual(d.ic.iloc[0], np.sqrt(.75))
            self.assertEqual(summarize('x',daily_ic(db,'x'))['n_days'],0)

    def test_locked_and_suspended(self):
        w, traded = rebalance(np.array([.5,0.,0.]),np.array([0.,.5,.5]),
                              np.array([-.1,.1,0]),np.full(3,.098),
                              np.array([True,True,False]),.001)
        np.testing.assert_equal(w,[.5,0.,0.])
        self.assertEqual(traded,0)

    def test_next_close_and_cost(self):
        close = pd.DataFrame({'600000':[1,1.05,1.05,1.05,1.05,1.05,1.05]})
        result = simulate(close,close,None,[0],.001)
        self.assertAlmostEqual(result[0][3],1/1.001-1)

    def test_minutes(self):
        times = list(pd.date_range('2024-01-02 09:35',periods=24,freq='5min'))
        times += list(pd.date_range('2024-01-02 13:05',periods=24,freq='5min'))
        bars = pd.DataFrame(dict(datetime=times,code='000001',close=np.arange(1,49)))
        args = ([pd.Timestamp('2024-01-02')],['000001'])
        self.assertAlmostEqual(five_minute_features(bars,*args)['尾盘反转'].iloc[0,0],1-48/42)
        with self.assertRaises(ValueError):
            five_minute_features(bars.iloc[:-1],*args)

    def test_holdout_does_not_change_selection(self):
        days = pd.bdate_range('2020-01-01',periods=210)
        bars = pd.MultiIndex.from_product([days,[str(i) for i in range(7)]],
                                          names=['date','code']).to_frame(index=False)
        bars['close'] = 10+np.random.default_rng(7).random(len(bars))
        bars = bars.assign(high=bars.close+.1,low=bars.close-.1,volume=100)
        first,_ = research(bars,days[135],.001)
        bars.loc[bars.date>=days[135],'close'] *= 1.02
        second,_ = research(bars,days[135],.001)
        self.assertEqual(first['train'],second['train'])
        self.assertEqual(first['selected'],second['selected'])
