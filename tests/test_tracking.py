from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.enhancement import Check, signal, Policy, target
from quantlab.crossmarket.tracking import GROSS, LIMIT, allocate, history, inventory, risk_window, score
from quantlab.timing.execution import Assumptions


class TrackingTests(unittest.TestCase):
    def setUp(self):
        n=70
        self.b=np.full(n,1./n)
        rng=np.random.default_rng(53)
        self.a=score(rng.normal(size=n))
        x=rng.normal(size=(126,n))*.015
        x[:,2]=np.nan
        self.r=risk_window(x,self.b,np.arange(n),self.a,pd.Index(["SH600000"]*n))

    def test_known_members_and_missing_scores(self):
        frame=pd.DataFrame({"rank":[.1,.5,.1]},index=[3,5,8])
        a,n=signal(frame,"rank",np.array([5,7,8,3]))
        self.assertEqual(n,3)
        np.testing.assert_allclose(a,[2/3,0,-1/3,-1/3])
        np.testing.assert_allclose(target(Policy("c","","clone"),self.b,None,None,None),GROSS*self.b)

    def test_active_limits_and_existing_inventory(self):
        b,a,r=self.b,self.a,self.r
        w=allocate(b,a,GROSS*b,r,limit=.005)
        self.assertTrue((w>=0).all())
        self.assertAlmostEqual(w.sum(),GROSS)
        d=w-GROSS*b
        self.assertLessEqual(abs(d).max(),.00401)
        self.assertLessEqual(r.tracking(d),.00501)
        self.assertTrue((np.abs(r.style@d)<=LIMIT+1.e-5).all())
        self.assertGreater(a@d,0.)
        sticky=allocate(b,a,w,r,fee=.03)
        np.testing.assert_allclose(sticky,w,atol=1.e-6)
        self.assertGreaterEqual(r.residual[2],.35**2)
        with self.assertRaises(ValueError):
            allocate(b,-a,-b,r)

    def test_prior_only_covariance(self):
        n=70
        x=np.random.default_rng(3).normal(10.,.2,(175,n))
        m=SimpleNamespace(close=x.copy(),factor=np.ones_like(x),amount=x.copy(),cap=x.copy(),
                          symbols=pd.Index(["SZ000001"]*n))
        i=np.arange(n)
        first=history(m,165,i,self.b)
        for key in ("close","amount","cap","factor"):
            getattr(m,key)[165:]=np.nan
        second=history(m,165,i,self.b)
        np.testing.assert_allclose(second.style,first.style)
        np.testing.assert_allclose(second.residual,first.residual)
        np.testing.assert_allclose(second.loadings,first.loadings)

    def test_inventory_actions_and_terminal(self):
        book=SimpleNamespace(shares=np.array([100,0,100]),cash=500.)
        day=SimpleNamespace(prior=np.array([10.,15.,11.]),signal=np.array([11.,np.nan,np.nan]),
                            terminal=np.array([False,False,True]),ratio=np.array([1.25,1.,1.]))
        weights,wealth=inventory(book,day,np.array([0,2]))
        self.assertAlmostEqual(wealth,1875.)
        np.testing.assert_allclose(weights,[1375/1875,0.])

    def test_unsettled_and_fee_mismatch_rejected(self):
        date=pd.Timestamp("2023-01-05")
        day=SimpleNamespace(date=date,prior=np.array([10.]),ratio=np.ones(1),terminal=np.zeros(1,bool),
                            lot=np.array([100]),tax=10.,mark=np.array([10.]),adv=np.array([1.e8]))
        book=SimpleNamespace(shares=np.zeros(1,dtype=int),cash=10000.,cfg=Assumptions(),multiplier=1.,
                             children=[(date,0,606,100,100,1000.,0.)],trades=[],previous=10000.)
        route=SimpleNamespace(minutes=(606,),price=np.array([[10.]]),capacity=np.array([[10000.]]),
                              buys=np.ones((1,1),bool),sales=np.ones((1,1),bool))
        with self.assertRaises(ArithmeticError):
            Check(book).update(book,day,route)
