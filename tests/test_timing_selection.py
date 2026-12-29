import unittest

import numpy as np
import pandas as pd

from quantlab.research_review import stationary
from quantlab.signal_quality import sharpe
from quantlab.timing.selection import analyze, frequencies, long_run_variance, resample, spa
from quantlab.timing.trial_archive import Archive


class SelectionTests(unittest.TestCase):
    def test_exact_circular_kernel_matches_direct_autocovariances(self):
        rng = np.random.default_rng(711)
        for n in (37,40):
            x = rng.normal(size=(n,4))
            z = x-x.mean(0)
            for block in (1,5,21):
                rho = 1.-1./block
                result = np.zeros(x.shape[1])
                for j in range(n):
                    k = (1.-j/n)*rho**j+(j/n)*rho**(n-j)
                    result += k * (z*np.roll(z,j,axis=0)).mean(axis=0)
                np.testing.assert_allclose(result,long_run_variance(x,block),atol=1e-13)

    def test_frequencies_match_explicit_shared_day_draws(self):
        x = np.random.default_rng(83).normal(size=(241,5))*.01
        ix = stationary(len(x),20,119)
        rates = frequencies(ix,len(x))
        mean,second,ratio = resample(x,rates)
        sample = x[ix]
        np.testing.assert_allclose(mean,sample.mean(1),atol=1e-16)
        np.testing.assert_allclose(second,(sample**2).mean(1))
        np.testing.assert_allclose(ratio,sharpe(sample.transpose(0,2,1)),atol=1e-12)

    def test_null_bounds_and_adverse_alternatives(self):
        rng = np.random.default_rng(123)
        diff = rng.normal(size=(365,4))*.002 + np.array([.00018,.00005,-.005,-.002])
        samples = frequencies(stationary(len(diff),10,499),len(diff))
        report = spa(diff,samples@diff,10)
        self.assertLessEqual(report["spa_lower"],report["spa_consistent"])
        self.assertLessEqual(report["spa_consistent"],report["spa_upper"])
        losing = diff-.02
        self.assertEqual(spa(losing,samples@losing,10)["spa_consistent"],1.)
        with self.assertRaises(ValueError):
            spa(np.zeros_like(diff),samples@diff,10)

    def test_family_corrects_instead_of_improving_significance(self):
        x = pd.DataFrame(np.random.default_rng(7).normal(0,.01,(252,8)))
        bounds,utility = analyze(x,10,249,benchmarks=(0,))
        self.assertTrue((bounds.family_p>=bounds.unadjusted).all())
        self.assertEqual(len(bounds),7)
        self.assertEqual(len(utility),2)
        with self.assertRaises(ValueError):
            analyze(x.iloc[::-1],10,149,benchmarks=(0,))
        with self.assertRaises(ValueError):
            analyze(x.assign(empty=np.nan),10,149,benchmarks=(0,))

    def test_archive_accounts_for_cash_and_aliases(self):
        index = pd.date_range("2021-01-01",periods=40)
        y = np.random.default_rng(83).normal(0,.01,40)
        x = pd.DataFrame(dict(ret=y,nav=(1+y).cumprod(),exposure=.25,fee=2.),index=index)
        a = Archive(index)
        a.add("first",x)
        a.add("repeat",x)
        self.assertEqual(len(a.paths),1)
        self.assertEqual(a.register[1]["canonical"],"first")
        for bad in [x.iloc[1:],x.assign(fee=-1.),x.assign(nav=x.nav*2),x.assign(exposure=2.)]:
            with self.assertRaises(ValueError):
                a.add("invalid",bad)
