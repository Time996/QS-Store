import unittest

import numpy as np
import pandas as pd
import torch

from quantlab.timing.deep_data import clock_tape, make_arrays, window
from quantlab.timing.deep_policy import PositionNet, annual_mask, fit_predict, utility
from quantlab.timing.deep_review import delayed_router
from tests.test_net_timing import sample


def tape(dates):
    n = len(dates)*31
    return pd.DataFrame(dict(date=dates.repeat(31),minute=np.tile(np.arange(571,602),len(dates)),
                        open=100,high=102,low=99,close=101,shares=np.arange(n)+1))


class CausalTests(unittest.TestCase):
    def test_patches_are_trailing(self):
        x = np.arange(700)[:,None]
        w = window(x,21,24)
        np.testing.assert_array_equal(w[-1,:,0],np.arange(698-21*23,699,21))
        self.assertTrue(np.isnan(w[0]).all())
        self.assertEqual(w[1,-1,0],0)
        self.assertTrue(np.isnan(w[1,:-1]).all())

    def test_new_data_and_late_bars_cannot_change_past(self):
        d,m = sample()
        t = tape(d.index)
        before,_ = make_arrays(d,m,t)
        cut = d.index[700]
        t.loc[(t.date>cut)|(t.minute>600), "close"] = 1234567
        d.loc[cut:,["close","factor","qty606","px606","high","low","amount","rv_bps"]] *= 4.
        # The ex-rights multiplier is known at the start of the day.
        d.loc[cut,"factor"] = 1.
        m.loc[cut:] *= -2
        after,_ = make_arrays(d,m,t)
        for k in before:
            np.testing.assert_allclose(before[k][:701],after[k][:701],err_msg=k)
        with self.assertRaises(ValueError):
            clock_tape(pd.concat([t,t.iloc[:1]]), d.index)

    def test_annual_purge(self):
        d,_=sample()
        z = np.ones((len(d),3))
        train = annual_mask(d,2020,z)
        self.assertLess(d.index[train[-1]+20].year,2020)
        self.assertEqual(d.index[train[-1]+21].year,2020)
        z[train[-1],1] = np.nan
        self.assertNotIn(train[-1],annual_mask(d,2020,z))

    def test_mature_only_error_memory(self):
        f=pd.DataFrame({"a":np.zeros(90),"b":np.ones(90)})
        y=pd.Series(np.ones(90))
        before=delayed_router(f,y)
        y.iloc[50:] = -1.
        after=delayed_router(f,y)
        pd.testing.assert_frame_equal(before.iloc[:56],after.iloc[:56])
        self.assertNotEqual(before.iloc[56,0],after.iloc[56,0])
        np.testing.assert_allclose(after.sum(axis=1),1)

    def test_training_day_alignment_and_cost_gradients(self):
        w=torch.linspace(.05,.95,401,requires_grad=True)
        r=torch.sin(torch.arange(401)*.7)*.01
        day=torch.arange(401)
        day[200:]+=3
        score=utility(w,r,day,True)
        score.backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertGreater(float(w.grad.abs().sum()),0.)
        with self.assertRaises(ValueError):
            utility(w,r,day*2,True)

    def test_fit_is_repeatable_and_does_not_read_test_labels(self):
        torch.set_num_threads(1)
        d,m=sample(680)
        arrays,_=make_arrays(d,m,tape(d.index))
        x={k:torch.as_tensor(v) for k,v in arrays.items()}
        train=np.arange(530)
        test=np.arange(552,680)
        y=np.random.default_rng(1).standard_normal((680,3))
        a=fit_predict(x,train,test,y,y[:,0]*.01,"robust",43,epochs=2)
        y[530:] = -100
        b=fit_predict(x,train,test,y,y[:,0]*.01,"robust",43,epochs=2)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(a[:,4:].sum(axis=1),1,atol=1e-6)
        self.assertTrue(np.all((a[:,3]>=.05)&(a[:,3]<=.95)))

    def test_flat_ignores_raw_tapes(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        net=PositionNet(4,3,"flat").eval()
        data={"context":torch.rand((4,4)),"regime":torch.rand((4,3))}
        p=net(data)
        data["tape"]=torch.randn((4,30,6))
        torch.testing.assert_close(p[1],net(data)[1])
