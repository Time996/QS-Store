import unittest
import numpy as np
from quantlab.expanded import lagged_any,group_returns,shift
from quantlab.breakout_check import compare
from quantlab.expanded_audit import hac


class ExpandedTests(unittest.TestCase):
    def test_windows(self):
        x=np.array([0,0,0,1,0,0,0,0])[:,None]
        self.assertEqual(lagged_any(x,3).ravel().tolist(),[False]*4+[True]*3+[False])
        self.assertEqual(shift(x,-1)[2,0],1)
        self.assertTrue(np.isnan(shift(x,-6)[-1,0]))

    def test_control_minimum(self):
        r=np.arange(12,dtype=float)[None,:]
        bins=np.array([[0]*6+[1]*6])
        event=(r==0)|(r>9)
        n,a,b=compare(event,np.isfinite(r),r,bins)
        self.assertEqual(n[0],1)
        self.assertEqual(a[0],0)
        self.assertEqual(b[0],3)

    def test_control_excludes_missing(self):
        r=np.array([[.2,.6,np.nan,-.3]])
        expected=group_returns(r,np.array([[0,0,0,1]]),np.isfinite(r))
        np.testing.assert_allclose(expected,[[.4,.4,np.nan,-.3]])

    def test_uncertainty(self):
        self.assertTrue(np.isnan(hac([1,2,3])))
        self.assertEqual(hac(np.ones(40)),0)

    def test_separated(self):
        import pandas as pd
        from quantlab.expanded_report import separated
        frame = pd.DataFrame({'session': [1, 2, 5, 6, 10, 12]})
        self.assertEqual(separated(frame).session.tolist(), [1, 6, 12])
