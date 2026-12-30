import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.screen import choose, flags, RiskPolicy
from quantlab.crossmarket.portfolio import pairing


class ScreenTests(unittest.TestCase):
    def test_most_active_stocks_are_ranked_within_their_own_group(self):
        active=np.r_[np.zeros(80),np.ones(20)]
        gain=np.r_[np.arange(80)+20,np.arange(20)]
        masks=flags(active,gain)
        np.testing.assert_array_equal(np.flatnonzero(masks["joint"]),np.arange(96,100))
        self.assertEqual(masks["strong"].sum(),20)
        self.assertFalse((masks["joint"] & masks["strong"]).any())
        gain=gain.astype(float)
        gain[80:]=np.nan
        self.assertFalse(flags(active,gain)["joint"].any())

    def test_failed_veto_distinct_from_ineligible_or_changed(self):
        f=pd.DataFrame(dict(sid=[0,1,2,3],t=[3]*4,network=[-.5,.1,.8,1.],
                            joint=[True,False,False,True]))
        shares=np.array([0,100,100,0])
        policy=RiskPolicy("network_joint","network",count=2,retain=2)
        rows=[]
        self.assertEqual(set(choose(f,policy,shares,None,rows)),{1,2})
        self.assertEqual((rows[0]["direct"],rows[0]["replaced"]),(1,1))
        f["joint"]=[True,False,False,False]
        self.assertEqual(set(choose(f,policy,shares,None,rows)),{2,3})
        self.assertEqual(rows[-1]["replaced"],0)

    def test_identical_paths_mean_zero_increment_and_undefined_ir(self):
        one=pd.DataFrame(dict(model="m",date=pd.bdate_range("2021-01-01",periods=45),
                              ret=np.sin(np.arange(45))*.01))
        with np.errstate(invalid="raise"):
            out=pairing(pd.concat([one,one.assign(model="c")]),[("m","c")]).iloc[0]
        self.assertEqual(out.delta,0.)
        self.assertTrue(np.isnan(out.information))
        self.assertEqual(out.adjusted_p,1.)
