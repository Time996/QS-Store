from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from quantlab.alpha158 import _alpha158_panel_one
from quantlab.crossmarket.alpha_features import features, histories, FIELDS, SCALE
from quantlab.crossmarket.alpha_models import design
from quantlab.crossmarket.challenger import align, guard, inventory
from quantlab.crossmarket.ranks import center, TECHNICAL


class AlphaChallengerTests(unittest.TestCase):
    def test_all_158_match_independent_panel_formulas(self):
        rng=np.random.default_rng(493)
        c=np.exp(rng.normal(.0,.02,(7,61)).cumsum(axis=1))*10
        c[0,-2:]=c[0,-1]
        o=c*rng.uniform(.99,1.01,c.shape)
        h,l=np.maximum(o,c)*1.005,np.minimum(o,c)*.995
        v=rng.integers(1,10000,c.shape).astype(float)
        data=(o,h,l,c,v,(o+c)*.5)
        panel={k:pd.DataFrame(x.T) for k,x in zip(["open","high","low","close","volume","vwap"],data)}
        expected=_alpha158_panel_one(panel)
        self.assertEqual(len(FIELDS),158)
        result=features(*data)
        for j,key in enumerate(FIELDS):
            np.testing.assert_allclose(result[:,j],expected[key].iloc[-1],atol=1.e-7,rtol=1.e-7,err_msg=key)
        z=center(result)
        self.assertLessEqual(np.max(abs(np.rint(z*SCALE)/SCALE-z)),.5/SCALE+1e-7)
        with self.assertRaises(ValueError):
            features(*(x[:,:60] for x in data))

    def test_exclude_decision_session_and_adjust_inverse_volume(self):
        x=np.ones((62,3))
        m=SimpleNamespace(high=x*11,low=x*9,close=x*10,factor=x*2,amount=x*1000)
        op,volume=10*x,100*x
        prior=histories(m,op,volume,61,[2,0])
        np.testing.assert_array_equal(prior[4],50.)
        np.testing.assert_array_equal(prior[5],20.)
        m.close[61]=10000
        op[61]=8000
        m.factor[61]=.01
        for a,b in zip(prior,histories(m,op,volume,61,[2,0])):
            np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            histories(m,op,volume,60,[1])

    def test_shapes_and_missing_logical_rank(self):
        data=pd.DataFrame(np.ones((4,35)),columns=TECHNICAL)
        data.iloc[3,12]=np.nan
        extra=np.full((4,158),-127,np.int8)
        rows=[3,1]
        both=design(data,extra,rows,"joint")
        self.assertEqual(both.shape,(2,193))
        self.assertEqual(both[0,12],0.)
        np.testing.assert_array_equal(both[:,35:],-1.)
        np.testing.assert_array_equal(both[:,:35],design(data,extra,rows,"base"))
        with self.assertRaises(ValueError):
            design(data,extra,rows,"unknown")

    def test_reordered_or_out_of_range_forecast_rejected(self):
        f=pd.DataFrame(dict(t=[12,12],sid=[1,3]))
        ex=f.assign(rank_a=[-.6,.6])
        with self.assertRaises(ValueError):
            align(f.copy(),ex.iloc[::-1],["rank_a"])
        with self.assertRaises(ValueError):
            align(f.copy(),ex.assign(rank_a=1.1),["rank_a"])
        x=align(f.copy(),ex,["rank_a"])
        target=inventory(x,4,["rank_a"])
        np.testing.assert_array_equal(target,[[0,.5,0,.5],[0,.1,0,.9]])

    def test_existing_holdings_must_replay(self):
        x=pd.DataFrame(dict(method=["half","gate"],symbol=["S","S"],days=[3,3],sharpe=[.1,.3],
                            net=.01,drawdown=-.1,exposure=.4,buys=1,sells=0))
        guard(x,pd.concat([x,x.assign(method=["new","more"])]))
        with self.assertRaises(ValueError):
            guard(x,x.assign(exposure=.2))
