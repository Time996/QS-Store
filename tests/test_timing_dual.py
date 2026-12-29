import unittest

import numpy as np
import pandas as pd
import torch

from quantlab.intraday.grid import CLOCK
from quantlab.timing.execution import Assumptions, Ledger
from quantlab.timing.dual_clock import DualBook, MinuteGrid, aligned, afternoon_input, clocks, AM, PM
from quantlab.timing.dual_train import DualPosition, proxy, windows
from tests.test_net_timing import sample


def setup(n=180):
    d,_=sample(n)
    d["close"]=d["px600"]=d["px606"]=10.
    d["qty606"]=1_000_000.
    shape=(n,241)
    g=MinuteGrid(np.full(shape,10.),np.full(shape,1_000_000.),np.zeros(shape),np.full(shape,10.1),
                 np.full(shape,9.9),d.index)
    return d,g


class TwoClocks(unittest.TestCase):
    def test_single_clock_reproduces_original_exactly(self):
        d,g=setup()
        start=d.index[50]
        rng=np.random.default_rng(301)
        w=pd.Series(rng.uniform(0,1,len(d)),index=d.index)
        d.px606=g.price[:,AM+6]=10+rng.normal(0,.08,len(d))
        d.qty606=g.quantity[:,AM+6]=rng.integers(5000,1000000,len(d)).astype(float)
        before=Ledger("002130",d,start).run(w)
        after=DualBook("002130",d,g,start).run(w,np.nan)
        np.testing.assert_allclose(before.nav,after.nav,rtol=1e-12)
        np.testing.assert_allclose(before.fill,after.am_fill)
        self.assertEqual(after.pm_fill.abs().sum(),0)

    def test_new_lots_locked_and_yesterdays_free(self):
        d,g=setup()
        d["amount"]=1.e9
        book=DualBook("002130",d,g,d.index[-3])
        path=book.run([1,1,0],[0,0,0])
        self.assertGreater(path.iloc[0].am_fill,0)
        self.assertEqual(path.iloc[0].pm_fill,0)
        self.assertEqual(path.iloc[0].locked,path.iloc[0].am_fill)
        self.assertEqual(-path.iloc[1].pm_fill,path.iloc[0].shares)
        self.assertGreater(path.iloc[1].shares,0)
        self.assertEqual(path.iloc[2].shares,0)
        self.assertTrue((path.sellable>=0).all())

    def test_next_child_does_not_see_subsequent_prices(self):
        d,g=setup()
        g.quantity[:]=30000.
        start=d.index[-1]
        ten=DualBook("002130",d,g,start,minutes=10)
        path=ten.run(1,0)
        self.assertEqual(path.am_fill.iloc[0],15000)
        self.assertEqual(path.pm_fill.iloc[0],0)
        self.assertEqual(path.fills.iloc[0],10)
        g.price[-1,AM+6:AM+16]=11
        self.assertEqual(ten.run(1,0).am_fill.iloc[0],0)

    def test_morning_is_independent_of_afternoon(self):
        d,g=setup()
        first=d.index[-1]
        p=DualBook("002130",d,g,first).run(.5,.2)
        g.price[-1,PM:]=8.
        q=DualBook("002130",d,g,first).run(.5,.2)
        self.assertEqual(p.am_fill.iloc[0],q.am_fill.iloc[0])
        self.assertEqual(p.am_order.iloc[0],q.am_order.iloc[0])
        g.price[:]=10.
        a=afternoon_input(g,d)
        g.price[:,PM+1:]=80.
        b=afternoon_input(g,d)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])

    def test_no_cross_clock_in_neural_head(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        net=DualPosition(4,3,5).eval()
        x={k:torch.randn((2,n,6)) for k,n in zip(["tape","short","week","long","afternoon"],[30,20,24,24,42])}
        x.update(context=torch.randn((2,4)),regime=torch.randn((2,3)),pm_context=torch.randn((2,5)))
        a=net(x)[1]
        x["pm_context"]+=10
        x["afternoon"]*=0
        b=net(x)[1]
        torch.testing.assert_close(a[:,0],b[:,0])
        self.assertFalse(torch.allclose(a[:,1],b[:,1]))

    def test_label_starts_at_afternoon_fill(self):
        d,g=setup()
        g.price[:,PM+6]=10.5
        g.price[-1,PM+6]=10.6
        a,_=windows(g,d)
        g.price[:,AM+6]=11
        b,_=windows(g,d)
        np.testing.assert_allclose(a[:,4],b[:,4],equal_nan=True)
        self.assertNotEqual(a[-6,0],b[-6,0])
        self.assertGreater(a[-6,4],0)
        self.assertTrue(np.isnan(a[-5:,4]).all())
        g.quantity[-1,PM+6]=0
        self.assertTrue(np.isnan(clocks(g,d).am.iloc[-1]))

    def test_t1_proxy_and_gap(self):
        x=torch.tensor([[0.,0.],[.8,0.],[.1,.2],[.3,.1]])
        pnl,turn,locked,end=proxy(x,torch.zeros_like(x),torch.tensor([1,2,3,5]))
        self.assertAlmostEqual(locked[0].item(),.8,places=6)
        self.assertTrue(torch.all(end>=locked))
        self.assertEqual(len(pnl),2)
        self.assertTrue(torch.allclose(pnl,-.00125*turn))

    def test_calendar_safety(self):
        d,g=setup()
        with self.assertRaises(ValueError):
            DualBook("002130",d,g,d.index[0],minutes=11)
        with self.assertRaises(ValueError):
            DualBook("002130",d,g,d.index[0],delay=0)
        f=pd.DataFrame(dict(symbol=["SZ002130"],minute=[725],date=[d.index[-1]]))
        with self.assertRaises(ValueError):
            aligned(f,d.index)
        self.assertEqual(CLOCK[AM],600)
        self.assertEqual(CLOCK[PM],870)

    def test_adv_budget_shared(self):
        d,g=setup()
        d["amount"]=1e7
        cfg=Assumptions(adv_fraction=.01)
        b=DualBook("002130",d,g,d.index[-1],minutes=10,cfg=cfg)
        p=b.run(1,1)
        self.assertEqual(p.am_fill.iloc[0],10000)
        self.assertEqual(p.pm_fill.iloc[0],0)


class RiskRules(unittest.TestCase):
    def test_cut_and_reentry_have_distinct_thresholds(self):
        from quantlab.timing.risk_budget import threshold_signal
        values=pd.Series([.6,.34,.4,.49,.5,.41,.35,.51])
        np.testing.assert_allclose(threshold_signal(values),[.55,.1,.1,.1,.55,.55,.1,.55])
        with self.assertRaises(ValueError):
            threshold_signal(values,.45,.4)

    def test_previous_outcomes_only(self):
        from quantlab.timing.risk_budget import matured_tilt
        d,_=sample()
        weights=pd.Series(.55,index=d.index)
        before=matured_tilt(d,weights)
        d.loc[d.index[400]:,"px606"]*=3
        after=matured_tilt(d,weights)
        pd.testing.assert_series_equal(before.iloc[:401],after.iloc[:401])
