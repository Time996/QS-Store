import unittest

import duckdb
import numpy as np
import pandas as pd

from quantlab.timing.execution import Assumptions, Ledger, adjust, cost, execute, order
from quantlab.timing.features import features, outcomes
from quantlab.timing.inputs import minute_sql
from quantlab.timing.style import DRIVERS, fill_cap, spreads
from quantlab.timing.evaluate import drawdown, match
from quantlab.timing.models import walk


def sample(n=900):
    rng = np.random.default_rng(51)
    dates = pd.bdate_range("2017-01-02",periods=n)
    def shocks():
        return rng.normal(0,.02,n)
    px = 10*np.cumprod(1+shocks())
    f = pd.DataFrame(dict(close=px,factor=1.,high=px*1.02,low=px*.98,amount=1.e8*(1+shocks()),
        coverage=30,traded=30,is_st=False,qty606=1.e6,qty616=1.e6,flags606=0.,flags616=0.,
        am_low=px*.98,am_high=px*1.02,am_vol=1.e6,last_vol=1.e5,signed_bar_vol=1.e4,marked_cash=1.e6*px,
        range2=.001,rv_bps=200,down_rv_bps=125,early_bps=2000,late_bps=1000), index=dates)
    for t in (571,575,585,595,600,606,616):
        f[f"px{t}"] = px*(1+.1*shocks())
    market = pd.DataFrame({k:shocks() for k in [*DRIVERS,"breadth","tail","panic","dispersion","cash_surge"]},index=dates)
    return f,market


class InformationClock(unittest.TestCase):
    def test_post_signal_mutation(self):
        d,m = sample()
        base,style = features(d,m)
        i = 600
        d.loc[d.index[i]:, ["close","volume","amount","high","low","rv_bps","px606","px616","qty606"]] = 42.
        d.loc[d.index[i+1]:, ["px600","am_vol","signed_bar_vol"]] = 1000
        m.loc[m.index[i]:] *= -10
        altered,after = features(d,m)
        for x,y in zip([*base,style],[*altered,after],strict=True):
            pd.testing.assert_frame_equal(x.iloc[:i+1], y.iloc[:i+1])

    def test_no_lookahead_at_fill(self):
        raw = pd.DataFrame(dict(symbol="SZ002130",date="2025-01-02",minute=np.arange(571,617),open=10,
                                high=11,low=9,close=10,shares=1,flags=0))
        raw.loc[raw.minute>600,["high","shares","close"]] = 1000
        with duckdb.connect() as db:
            db.register("minutes",raw)
            r = db.execute(minute_sql()).df().iloc[0]
        self.assertEqual((r.am_vol,r.coverage,r.am_high,r.px600),(30,30,.11,.1))
        self.assertEqual(r.px606,10)

    def test_monthly_label_purge_including_today(self):
        d,m = sample()
        panels,_ = features(d,m)
        y = outcomes(d)
        start = "2020-05-01"
        pred = walk(panels,d,y,start)
        altered = y.copy()
        for h in altered:
            exits = d.index.to_series().shift(-h)
            altered.loc[exits.ge(start),h] = 50.
        replay = walk(panels,d,altered,start)
        may = d.index.to_period("M")==pd.Period("2020-05")
        self.assertTrue(pred[may].notna().all().all())
        pd.testing.assert_frame_equal(pred[may], replay[may])

    def test_cap_inference_uses_same_date_percent_only(self):
        dates=pd.bdate_range("2026-09-30",periods=4)
        d=pd.DataFrame(dict(stock_code="002130",date=dates,close=12.,circ_mv=[152.,np.nan,np.nan,np.nan]))
        v=pd.DataFrame(dict(stock_code="002130",date=dates[:3],volume=1000.,turn=[1.,2.,0.]))
        result=fill_cap(d,v)
        self.assertEqual(result.inferred.tolist(),[False,True,False,False])
        self.assertEqual(result.circ_mv.iloc[:2].tolist(),[152.,600000.])
        self.assertTrue(result.circ_mv.iloc[2:].isna().all())

    def test_reference_ranks_ignore_next_return(self):
        pool = np.ones((1,10),bool)
        a = np.arange(10)[None,:].astype(float)
        zero = np.zeros_like(a)
        zero[0,0] = -.1
        self.assertAlmostEqual(spreads(a,pool,zero)[0],.05)
        zero[0,9] = np.nan
        self.assertAlmostEqual(spreads(a,pool,zero)[0],.05)


class InventoryTest(unittest.TestCase):
    def test_lot_limit_capacity_and_direction(self):
        cfg = Assumptions()
        def fill(n,price=10.,flag=0):
            return execute(n,500,30000.,price,4000,flag,10.,1e7,.098,5.,1.,cfg)
        self.assertEqual(fill(500)[0],200)
        self.assertEqual(fill(500,flag=4)[0],100)
        self.assertEqual(fill(500,flag=32)[0],0)
        self.assertEqual(fill(500,11)[2],"limit")
        self.assertEqual(fill(-500,9)[2],"limit")
        self.assertEqual(fill(-500,11)[0],-200)
        with self.assertRaises(ValueError):
            fill(-600)
        with self.assertRaises(ValueError):
            order(0,100,10,1.1,.01)
        self.assertEqual(order(93,10,10,0.,.04),-93)

    def test_fee_affordability_and_reference(self):
        cfg = Assumptions()
        self.assertGreaterEqual(cost(1000,1e8,10,cfg),5.5)
        self.assertAlmostEqual(cost(-1000,1e8,10,cfg)-cost(1000,1e8,10,cfg),1.)
        self.assertEqual(execute(100,0,1000,10,10000,0,10,1e8,.1,10,1.,cfg)[0],0)
        held,cash = adjust(301,100.,8.,1.25)
        self.assertAlmostEqual(cash+held*8,100+301*10)
        self.assertIsInstance(held,int)

    def test_no_synthetic_trades_or_cash_leverage(self):
        d,_ = sample(50)
        start = d.index[-10]
        d.loc[start, "qty606"] = 0.
        book = Ledger("002130",d,start)
        w = pd.Series([1.,1.,0.,np.nan]*2+[1.,0.],index=book.index)
        p = book.run(w)
        self.assertEqual(p.status.iloc[0],"unavailable")
        self.assertGreater(p.fill.iloc[1],0)
        self.assertLess(p.fill.iloc[2],0)
        self.assertEqual(p.fill.iloc[3],0)
        self.assertTrue((p.cash>=0).all() and (p.shares>=0).all() and (p.exposure<=1).all())
        self.assertTrue(p.index.is_unique)
        self.assertEqual(match(book,w,p,1.).index.tolist(),p.index.tolist())
        self.assertAlmostEqual(p.nav.iloc[-1],np.prod(1+p.ret))

    def test_decision_size_independent_of_fill(self):
        d,_ = sample(50)
        start = d.index[-1]
        p = Ledger("002130",d,start).run(.8)
        d.loc[start,"px606"] *= 1.2
        d.loc[start,"close"] *= .5
        q = Ledger("002130",d,start).run(.8)
        self.assertEqual(p.request.iloc[0],q.request.iloc[0])
        self.assertEqual(q.fill.iloc[0],0)
        self.assertAlmostEqual(drawdown([-.05,.01]),-.05)
