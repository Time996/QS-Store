import importlib.util
import unittest
import numpy as np
import pandas as pd
from quantlab.tape_windows import anchors, daily_input, inputs
from quantlab.tape_lab import scores


class TapeTest(unittest.TestCase):
    def test_boundaries(self):
        f = pd.DataFrame({'segment':np.repeat([0,1],125)})
        np.testing.assert_equal(anchors(f,30),[100,110,225,235])

    def test_history(self):
        d = pd.DataFrame({'px':np.arange(1.,251.)*10,'raw_close':np.arange(1.,251.),'amount':10.},
                         index=pd.date_range('2020-01-01',periods=250))
        date = d.index[-3]
        a,prev = daily_input(d,date)
        d.loc[date:,'px'] = 1e4
        np.testing.assert_equal(a,daily_input(d,date)[0])
        self.assertEqual(prev,247)

    def test_future_not_in_inputs(self):
        f = pd.DataFrame({'source_time':pd.date_range('2026-05-06 09:30',periods=120,freq='3s'),
                          'mid':10.,'obi5':0.,'spread_bps':1.,'bid1_price':9.99,'ask1_price':10.01})
        for side in ('bid','ask'):
            for i in range(1,6):
                f[f'{side}{i}_size'] = 100
        def make():
            return inputs(f,np.array([100]),np.ones(10),10)
        before = make()
        f.loc[101:,['mid','obi5','bid1_size']] = 50
        for x,y in zip(before,make()):
            np.testing.assert_equal(x,y)

    def test_execution(self):
        d = pd.DataFrame(dict(xhdown=[1.,0.],xhflat=[0.,0.],xhup=[0.,1.],
                              hmid=[-1.,1.],hwait=[-2.,2.],hsell=[-3.,3.],hlift=[-4.,0.]))
        a = scores(d,'h','x')
        self.assertEqual(a['brier'],0)
        self.assertEqual(a['saving_bp'],1)
        self.assertEqual(a['sell_bp'],1.5)

    @unittest.skipUnless(importlib.util.find_spec('torch'),'requires torch')
    def test_folds(self):
        from quantlab.tape_train import splits
        d = pd.DataFrame({'train':[True]*6+[False]*7,'code':list('abcdefabcdefg')})
        for name,train,test in splits(d):
            self.assertFalse((train&test).any())
            if name=='unseen':
                self.assertFalse(set(d.code[train])&set(d.code[test]))
