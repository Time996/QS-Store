import unittest
import numpy as np
import pandas as pd
from quantlab.evidence_data import label,second
from quantlab.evidence_lab import auc,geometry,independent


class EvidenceTests(unittest.TestCase):
    def test_session_bounds(self):
        valid,idx=second(np.array([34200,41399,41400,46799,46800,53819,53820]))
        np.testing.assert_equal(valid,[1,1,0,0,1,1,0])
        np.testing.assert_equal(idx,[0,7199,7200,14219])

    def test_reversal_and_failed_breakout(self):
        p=np.full(1801,10.)
        p[300]=10.25
        p[301]=9.5
        y=label(p,np.array([1]),np.array([10.1]),np.array([9.9]))
        self.assertTrue(y['breakout'][0])
        self.assertFalse(y['held_up'][0])
        self.assertFalse(y['reversal'][0])
        p[2]=9.9
        p[1800]=9.95
        y=label(p,np.array([1]),np.array([10.1]),np.array([9.9]))
        self.assertTrue(y['held_down'][0])

    def test_alerts(self):
        f=pd.DataFrame(dict(date=['a']*4+['b'],code=['x','y','x','x','x'],second=[0,0,1799,1800,0]))
        self.assertEqual(independent(f).index.tolist(),[0,3,1,4])

    def test_train_only_prior_and_auc(self):
        f=pd.DataFrame(dict(price=[1]*4,low30=[1]*4,high30=[1]*4,
                            train=[True,True,False,False],y=[False,True,False,False]))
        np.testing.assert_equal(geometry(f,'y').values,[.5]*4)
        self.assertEqual(auc(f.y,pd.Series([1,1,1,1])),.5)
