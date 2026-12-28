import unittest
import numpy as np
import pandas as pd
import torch
from quantlab.deep.wall_net import WallNet, split_data, exposure


class WallNetTests(unittest.TestCase):
    def test_no_future_changes(self):
        model=WallNet().eval()
        x=torch.randn(10,48,9)
        with torch.no_grad():
            p,aux=model(x)
            x[6,20:]+=10
            x[7:]+=1
            q,after=model(x)
        torch.testing.assert_close(p[:2],q[:2])
        torch.testing.assert_close(aux[6,:20],after[6,:20])

    def test_labels_and_normalization(self):
        x=np.ones((25,48,9),dtype=np.float32)
        close=pd.Series(np.arange(1.,26.))
        x[16:,:,:8]=100
        data,train,valid,y,mean,scale=split_data(x,close,16)
        self.assertEqual(np.flatnonzero(train)[-1]+8,15)
        self.assertAlmostEqual(y[train][-1],16/13-1)
        self.assertEqual(mean[0],1.)
        x[10]=0
        self.assertFalse(split_data(x,close,16)[2][6:11].any())

    def test_clamping(self):
        self.assertEqual(exposure(pd.Series([-1.,0.,1.])).tolist(),[0.,.5,1.])
