import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from quantlab.research_review import stationary
from quantlab.timing.calibrate import shrink
from quantlab.timing.comparison import paired
from quantlab.timing.distribution import (
    WIDTH, CUTS, MODELS, DistributionNet, check, encode, inventory, moments, objective,
    ordinal, prior, read_output,
)
from quantlab.timing.distribution_review import metrics


class OrdinalRisk(unittest.TestCase):
    def test_cutoffs_ties_tails_and_log_scores(self):
        y = np.array([-10.,-1.,0.,.001,4.7])
        np.testing.assert_array_equal(ordinal(y),[0,CUTS.index(-1.),CUTS.index(0.),CUTS.index(0.)+1,WIDTH-1])
        pdf = np.eye(WIDTH)[ordinal(y)]
        m = metrics(pdf,y)
        self.assertEqual((m["up_rate"],m["left_rate"]),(.4,.4))
        for name in ("up_brier","left_brier","nll","rps"):
            self.assertAlmostEqual(m[name],0.)
        with self.assertRaises(ValueError):
            ordinal(np.array([np.nan]))

    def test_loss_and_tail_budget(self):
        z = np.array([[.1]*3,[-1.2]*3,[-3.7]*3])
        y = encode(z)
        mu, risk = moments(y)
        loose, capped = inventory(y)
        self.assertTrue((mu[1:]<mu[:-1]).all())
        self.assertTrue((risk[1:]>risk[:-1]).all())
        self.assertEqual(capped[0],loose[0])
        self.assertTrue((capped[1:]<loose[1:]).all())
        self.assertTrue((capped>=0).all() and (loose<=1).all())
        self.assertLess(objective(10*y,y),objective(torch.zeros_like(y),y))
        check(y.numpy())
        with self.assertRaises(ValueError):
            check(y.numpy()*2)

    def test_bounded_calibration_never_reads_label_before_maturity(self):
        n = 100
        a = np.full((n,3),-1.7)
        b = a.copy()
        b[40:,:] = .20
        base = encode(a).numpy()
        pred = encode(-a).numpy()
        predictions, mix = shrink(base,pred,b,length=35,minimum=10)
        check(predictions)
        for j,h in enumerate([1,5,20]):
            self.assertTrue((mix[:40+h+1,j]==0).all())
            self.assertGreater(mix[40+h+1,j],0)
            self.assertTrue((mix[:,j]<=1).all())
        _,identical = shrink(base,base,b,length=35,minimum=10)
        self.assertFalse(identical.any())

    def test_nonmonotonic_missing_signal_does_not_impute_future(self):
        rng = np.random.default_rng(401)
        labels = rng.normal(size=(140,3))
        labels[30:36] = np.nan
        pred = encode(rng.normal(size=(140,3))).numpy()
        base = np.ones_like(pred) / WIDTH
        before,_ = shrink(base,pred,labels,minimum=5)
        labels[70:] = 3.
        after,_ = shrink(base,pred,labels,minimum=5)
        np.testing.assert_array_equal(before[:72],after[:72])

    def test_training_and_prediction_shape(self):
        actual = encode(np.zeros((6,3)))
        base = prior(actual.sum(0))
        model = DistributionNet(3,2,base)
        x = {k:torch.randn(6,t,6) for k,t in zip(["tape","short","week","long"],[30,20,24,24])}
        x.update(regime=torch.zeros(6,2),context=torch.zeros(6,3))
        out = model(x)
        self.assertEqual(out.shape,(6,3,WIDTH))
        loss = objective(out,actual)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((base>0).all())
        self.assertIsNotNone(model.encoders[0].projection.weight.grad)

    def test_prediction_cache_rejects_overlap(self):
        dates = pd.date_range("2025-01-02",periods=3)
        pdf = np.full((3,3,WIDTH),1/WIDTH)
        args = {k:pdf for k in (*MODELS,"base")}
        with TemporaryDirectory() as td:
            path = Path(td)/"bundle.npz"
            np.savez(path,test=dates.to_numpy(dtype="datetime64[D]"),last_exit=np.datetime64("2025-01-02"),
                     n=1000,**args)
            with self.assertRaises(ValueError):
                read_output(path,dates)

    def test_inference_paired_calendar_and_symmetric_contrasts(self):
        rng = np.random.default_rng(3)
        a = rng.normal(0,.01,300)
        b = rng.normal(.0005,.01,300)
        returns = pd.DataFrame(dict(a=a,b=b))
        ix = stationary(300,10,199)
        results = paired(returns,[("a","b"),("b","a")],ix)
        self.assertAlmostEqual(results.delta.sum(),0.)
        self.assertAlmostEqual(results.sim_hi[0],-results.sim_lo[1])
        self.assertAlmostEqual(results.p_adjusted[0],results.p_adjusted[1])
        with self.assertRaises(ValueError):
            paired(returns.assign(a=np.nan),[("a","b")],ix)
