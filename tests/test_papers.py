import unittest
import numpy as np
import pandas as pd
from quantlab.papers import load
from quantlab.research_flow import signed_flow
from quantlab.research_cost import target, simulate
from quantlab.research_review import stationary, adjustment, inference


class PapersTest(unittest.TestCase):
    def test_catalogue(self):
        papers = load()
        self.assertGreaterEqual(len(papers),61)
        for row in papers:
            self.assertTrue(row['url'].startswith('https://'))
            self.assertTrue(row['authors'] and row['finding'] and row['application'])

    def test_price_aware_flow(self):
        b,a,q,r = map(pd.Series,[[10.,10.,11.,10.],[12.,12.,13.,11.],
                                 [8.,9.,6.,7.],[5.,3.,4.,2.]])
        np.testing.assert_equal(signed_flow(b,a,q,r).to_numpy()[1:],[3.,9.,-8.])

    def test_buffer(self):
        x=np.arange(10.)
        held=np.array([0,0,0,0,0,.1,.4,0,0,.5])
        self.assertEqual(np.flatnonzero(target(x,held,'retain')).tolist(),[6,9])
        self.assertEqual(np.flatnonzero(target(x,held,'full')).tolist(),[8,9])
        self.assertAlmostEqual(target(x,held,'partial').sum(),1)
        np.testing.assert_equal(target(x,np.zeros(10),'combined'),target(x,held,'full'))

    def test_entry_lag_and_block(self):
        days=pd.date_range('2024-01-01',periods=7)
        changes=np.zeros((7,5))
        changes[1:3,-1]=.1
        allowed=np.ones_like(changes,dtype=bool)
        data=days,np.arange(5),changes,allowed,allowed
        s={0:(np.arange(5),np.arange(5))}
        path=simulate(data,s,'full',0)
        np.testing.assert_allclose(path.nav.iloc[:2],[1,1.1])
        allowed[1,-1]=False
        self.assertEqual(simulate(data,s,'full',0).nav.iloc[-1],1.)

    def test_adjustment(self):
        np.testing.assert_allclose(adjustment([.03,.01,.02],'holm'),[.04,.03,.04])
        np.testing.assert_allclose(adjustment([.03,.01,.02],'bh'),[.03,.03,.03])
        x=stationary(20,5,10)
        self.assertTrue((x>=0).all() and (x<20).all())
        np.testing.assert_array_equal(x,stationary(20,5,10))
        frame=pd.DataFrame({'a':np.arange(12),'b':np.arange(12)})
        result=inference(frame,3)
        self.assertTrue(result.loc['a'].equals(result.loc['b']))
        with self.assertRaises(ValueError):
            inference(frame.mask(frame==0),3)
