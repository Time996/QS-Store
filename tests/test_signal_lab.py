import unittest
import numpy as np
import pandas as pd
from quantlab.multiscale import blocks, partition
from quantlab.signal_portfolio import execute
from quantlab.book_language import changes, prior_sum, outcomes


class SignalTests(unittest.TestCase):
    def test_stride_uses_only_selected_history(self):
        c = np.linspace(5,10,241)[None,:]
        a = np.full_like(c,100.)
        x = blocks(c,c+.1,c-.1,a,24,10)
        self.assertEqual(x.shape,(1,24,5))
        self.assertAlmostEqual(x[0,-1,0],np.log(10/c[0,-11])/(.03*np.sqrt(10)),places=6)
        old = blocks(c,c+.1,c-.1,a,20,1)
        c[0,-40] = np.nan
        np.testing.assert_equal(old,blocks(c,c+.1,c-.1,a,20,1))
        self.assertFalse(blocks(c,c+.1,c-.1,a,24,10)[0,-4].any())

    def test_period_crossings(self):
        d = pd.DataFrame(dict(date=pd.to_datetime(['2020-12-15','2021-02-01','2023-12-22','2024-01-01'])))
        d['end'] = d.date+pd.Timedelta(days=30)
        self.assertEqual(partition(d).tolist(),['purge','valid','purge','test'])

    def test_cash_limit(self):
        held,cash,traded,blocked = execute(np.array([.8,0]),.2,np.array([0.,1.]),
                                           np.array([True,True]),np.array([False,True]),.001)
        self.assertAlmostEqual(held[0],.8)
        self.assertAlmostEqual(blocked,.8)
        self.assertAlmostEqual(cash,0.)
        self.assertAlmostEqual(held.sum()+traded*.001,1.)

    def test_prior_only(self):
        np.testing.assert_equal(prior_sum(np.array([10,11]),[10,1,9,11],[100,1,2,4]),[3,102])

    def test_no_cross_gap(self):
        f = pd.DataFrame({'source_time':pd.to_datetime(['2026-01-01 '+x for x in
            ['11:29:54','11:29:57','13:00:00','13:00:03','13:00:06']])})
        for i in range(1,6):
            f[f'bid{i}_price'] = 10-i*.01
            f[f'ask{i}_price'] = 10+i*.01
            f[f'bid{i}_size'] = 100
            f[f'ask{i}_size'] = 50
        f['bid1_size'] = [100,30,100,30,100]
        z = changes(f)
        self.assertEqual(z.bid_recover.tolist(),[False,False,False,False,True])
        self.assertEqual([r['n'] for r in outcomes(z,'x','y') if r['event']=='all'],[3])
