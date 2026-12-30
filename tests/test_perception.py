import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.perception import (
    MISSING, CHANNELS, STEPS, PATCHES, WIDTH, N_PATH, curves, patch, compress, events, morning_features,
)


class PerceptionTests(unittest.TestCase):
    def test_boundaries_and_quantization(self):
        self.assertEqual(N_PATH,120)
        self.assertEqual(WIDTH,135)
        self.assertEqual(tuple(x*PATCHES for x in STEPS),(6,30,126,756))
        x=np.linspace(-1.,1.,4001)
        self.assertLessEqual(abs(compress(x).astype(float)/127.-x).max(),.5/127.+1.e-9)
        np.testing.assert_equal(compress([np.nan,np.inf,-2.,2.,0.]),[MISSING,MISSING,-127,127,0])

    def test_prices_at_and_after_clock_never_change_prior_tokens(self):
        px=(1.02**np.arange(800,dtype=float))[:,None]
        money=np.ones_like(px)*1e8
        turn=np.ones_like(px)
        t,j=np.array([790]),np.array([0])
        a=curves(px,money,turn)
        before=patch(a,t,j,126,0)
        self.assertEqual(int(patch(a,t,j,1,0)[0,0]),round(127*np.tanh(np.log(1.02)/.04)))
        self.assertEqual(before[0,CHANNELS.index("downside")],-127)
        self.assertEqual(before[0,CHANNELS.index("pressure")],127)
        px[790:]=.1
        money[790:]=0.
        turn[790:]=20.
        b=curves(px,money,turn)
        for w in STEPS:
            for lag in range(PATCHES):
                np.testing.assert_equal(patch(a,t,j,w,lag),patch(b,t,j,w,lag))

    def test_missing_history_and_stale_prices_are_masked(self):
        x=np.ones((50,1))
        t,j=np.array([36]),np.array([0])
        np.testing.assert_equal(patch(curves(x,x,x),t,j,21,1),MISSING)
        bad=x.copy()
        bad[32:34]=np.nan
        np.testing.assert_equal(patch(curves(bad,x,x),t,j,5,0),MISSING)
        flat=patch(curves(x,x,x),t,j,5,0)
        self.assertNotIn(MISSING,flat)
        self.assertEqual(flat[0,0],0.)

    def test_disclosures_and_partial_session_mask(self):
        a=events(np.array([-1,1,5,6,20,21]))
        np.testing.assert_equal(a.argmax(axis=1),[3,0,0,1,1,2])
        np.testing.assert_equal(a.sum(axis=1),127)
        data=pd.DataFrame(dict(seen=[23,24],early_qty=1000.,last_qty=200.,imbalance=.3,locus=.5,
                               relative_mean=.1,range_bp=80.,jumps=.2,risk_bp=20.,down_bp=10.,late_push=1.))
        b=morning_features(data,np.full(2,10.),np.full(2,1.e6))
        self.assertTrue(np.isnan(b[0]).all())
        np.testing.assert_allclose(b[1,[0,1,8]],[.01,.2,.25])
