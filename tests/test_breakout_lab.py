import unittest
import importlib.util
import numpy as np
import pandas as pd
from quantlab.breakout_lab import bucket, ic


class FactorTests(unittest.TestCase):
    def test_separate_dates_and_ties(self):
        a = pd.Series([1,2,3,4,5,6,6,6,6,6],index=[0]*5+[1]*5)
        self.assertEqual(bucket(a).tolist(), [1,2,3,4,5]+[3]*5)
        result = ic(a,-a)
        self.assertAlmostEqual(result.loc[0],-1)
        self.assertTrue(np.isnan(result.loc[1]))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires requirements-deep.txt')
class ModelTests(unittest.TestCase):
    def test_purge(self):
        from quantlab.breakout_model import split
        d = pd.DataFrame(dict(date=pd.to_datetime(['2020-01-01','2020-12-31','2021-01-04',
                                                   '2023-12-29','2024-01-02'])))
        d['end'] = d.date + pd.Timedelta(days=30)
        self.assertEqual(split(d).tolist(),['train','purge','valid','purge','test'])

    def test_train_only_inputs(self):
        from quantlab.breakout_model import inputs,FEATURES
        d = pd.DataFrame({k:[1.,2.,3.,99.] for k in FEATURES})
        a,med,_ = inputs(d,d.index<3)
        self.assertEqual(med.iloc[0],2)
        d.iloc[-1,:] = np.nan
        b,_,_ = inputs(d,d.index<3)
        np.testing.assert_equal(a[:3].numpy(),b[:3].numpy())
        self.assertTrue(np.isfinite(b.numpy()).all())

    def test_path_labels(self):
        from quantlab.breakout_model import targets
        d = pd.DataFrame(dict(net20=[.15,.3,0],worst=[-.08,-.11,0],base20=[0,0,0]))
        np.testing.assert_equal(targets(d)[:,:2],[[1,0],[0,1],[0,0]])
