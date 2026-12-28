import unittest
import numpy as np
import pandas as pd
from quantlab.phase import identify, inventory


class PhaseTests(unittest.TestCase):
    def test_path(self):
        d=pd.DataFrame(dict(date=['a']*4,second=[1800,1860,1920,1980],
            high30=[10,10.05,10.05,10.06],low30=9,price=[9.9,10.05,10.01,10.06],
            ret_300=0,flow_300=0,intensity_300=1,intensity_1800=1,ret_1800=0,
            flow_60=.1,ret_60=0,flow_900=0,peak240=0,floor240=0,mom20=0))
        np.testing.assert_equal(identify(d),[0,4,5,6])
        np.testing.assert_equal(identify(d.iloc[:3]),[0,4,5])
        d.loc[2:,'second']+=1800
        np.testing.assert_equal(identify(d),[0,4,0,4])

    def test_sell_only_overnight_lots(self):
        g=pd.DataFrame(dict(date=['a','a','b','b'],second=[1,2,1,2],now=10,prev=10))
        result=inventory(g,[.5,0,.9,0],0)
        self.assertEqual(result.shares.tolist(),[50000,50000,90000,40000])
        self.assertTrue((result.cash>=0).all())
        self.assertTrue((result.nav==1).all())

    def test_limit_and_fees(self):
        g=pd.DataFrame(dict(date=['a','b','c'],second=1,now=[11,10,9],prev=10))
        result=inventory(g,[1,1,0],5)
        self.assertEqual(result.trade.tolist(),[0,99900,0])
        self.assertAlmostEqual(result.cost.sum(),499.5)

    def test_band(self):
        g=pd.DataFrame(dict(date=['a','b'],second=1,now=10,prev=10))
        self.assertEqual(inventory(g,[.5,.56],0,.1).trade.tolist(),[50000,0])
