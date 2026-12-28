import unittest
from importlib.util import find_spec
import numpy as np
import pandas as pd
from quantlab.transfer_review import OUT, NAMES, vwap, clock_interval


class Review(unittest.TestCase):
    def test_delayed_volume_price(self):
        ticks=pd.DataFrame(dict(time_s=[34202,34203,34232,34233],
            price_x10000=[50000,10000,30000,40000],volume=[1,1,3,1]))
        self.assertEqual(vwap(ticks,0),2.5)
        self.assertTrue(np.isnan(vwap(ticks,100)))

    def test_clock_effect_removed(self):
        g=pd.DataFrame(dict(date=np.repeat(np.arange(40),2),second=[1,2]*40))
        np.testing.assert_allclose(clock_interval(g,g.second-1,g.second*10),[0,0])

    def test_saved_forecasts(self):
        d=pd.read_csv(OUT/'scores.csv.gz')
        self.assertFalse(d.duplicated(['pool','date','second']).any())
        self.assertEqual(d.groupby('pool').date.nunique().to_dict(),dict(depth=10,trade=67))
        for name in NAMES:
            for first,second in [('breakout','held_up'),('reversal','held_down')]:
                a,b=d[name+'_'+first],d[name+'_'+second]
                self.assertTrue(((a<=1)&(b>=0)&(a>=b)).all())


@unittest.skipUnless(find_spec('torch'),'optional training dependency')
class Training(unittest.TestCase):
    def test_cut(self):
        from quantlab.transfer_model import partition
        d=pd.DataFrame(dict(date=['2026-05-01','2026-09-02','2026-06-01','2026-09-01','2026-12-21'],
                            code=['x','x']+['002130']*3))
        self.assertEqual([np.flatnonzero(i).tolist() for i in partition(d,False)],[[0],[2],[3]])

    def test_logistic(self):
        from quantlab.transfer_model import logistic
        beta=logistic(np.ones((4,1)),np.array([1,1,1,0]),np.zeros((1,1)))
        self.assertAlmostEqual(beta[0],np.log(3))

    def test_train_normalization(self):
        from quantlab.transfer_model import TRADE, SPANS, inputs
        fields='price high30 low30 second rising prev index_000300_1 index_000300_5 index_000300_20 breadth1 breadth5 breadth20 mom5 mom20 mom60 mom240 peak240 floor240'.split()
        d=pd.DataFrame({k:[1,2,3] for k in fields+[f'{f}_{t}' for f in TRADE for t in SPANS]})
        before=inputs(d,d.index<2,False)
        d.loc[2]=999
        for a,b in zip(before,inputs(d,d.index<2,False)):
            np.testing.assert_equal(a[:2].numpy(),b[:2].numpy())
