import unittest

import numpy as np
import pandas as pd
import torch

from quantlab.deep.wall_policy import Policy, patterns, net_reward, account


class PolicyTests(unittest.TestCase):
    def test_confirmation_separate_from_features(self):
        p=np.arange(40,dtype=float)+100
        frame=pd.DataFrame(dict(open=p,high=p+.1,low=p-.1,close=p,volume=100))
        x,e,z=patterns(frame)
        frame.loc[34,'close']=70
        a,b,y=patterns(frame)
        pd.testing.assert_frame_equal(x.iloc[:34],a.iloc[:34])
        pd.testing.assert_frame_equal(e.iloc[:34],b.iloc[:34])
        self.assertNotEqual(y[30],z[30])

    def test_future_observations_do_not_change_policy(self):
        m=Policy().eval()
        x=torch.randn(1,28,43)
        bars=torch.randn(28,48,9)
        flags=torch.zeros(28,12)
        a,_=m(x,(bars,flags))
        x[:,20:]=100
        bars[20:]=200
        flags[20:]=1
        b,_=m(x,(bars,flags))
        torch.testing.assert_close(a[:,:20],b[:,:20])

    def test_training_objective_reconciles(self):
        px=pd.Series([10.,10.,10.2,10.1,10.15])
        w=pd.Series([.25,.75,.2,.2])
        log=account(px,w.diff().fillna(w),10,0.)
        path=np.r_[1,log.nav.to_numpy()]
        dd=(1-path/np.maximum.accumulate(path)).max()
        returns=torch.tensor(px.pct_change().iloc[2:].to_numpy())[None,:]
        value=net_reward(torch.tensor([[.25,.75,.2]],dtype=torch.float64),returns)
        self.assertAlmostEqual(value.item(),np.log(path[-1])-.25*dd)
