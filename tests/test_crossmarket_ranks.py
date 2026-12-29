from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.ranks import (
    TECHNICAL, bounds, center, cross_diagnostics, rank_ic, sections, split,
)
from quantlab.crossmarket.signals import VALUATION


class CrossRankTests(unittest.TestCase):
    def test_ties_missing_and_past_sections(self):
        z = np.array([[0., 1.], [0., np.nan], [1., 4.], [1., 5.]])
        x = center(z)
        np.testing.assert_allclose(x[:, 0], [-.5, -.5, .5, .5])
        np.testing.assert_allclose(x[:, 1], [-2/3, np.nan, 0, 2/3], atol=1e-7)
        self.assertEqual(sections(np.array([1,1,3,5,5])), [slice(0,2), slice(2,3), slice(3,5)])
        with self.assertRaises(ValueError):
            sections(np.array([2,1,3]))
        self.assertTrue(set(TECHNICAL).isdisjoint(VALUATION))

    def test_annual_embargo_in_sessions(self):
        m = SimpleNamespace(dates=pd.bdate_range("2018-01-01", "2020-12-31"))
        t = np.arange(len(m.dates))
        train, test = split(m, t, 2020)
        self.assertLess(t[train].max()+20, t[test].min())
        self.assertTrue((m.dates[train].dayofweek == 0).all())
        self.assertTrue((m.dates[test].year == 2020).all())

    def test_high_sleeve_and_size_control(self):
        y = center(np.arange(50.))[:, 0]
        x = np.column_stack([y, -y])
        ret = np.arange(50.) / 100.
        stat = cross_diagnostics(x, y, ret, y)
        np.testing.assert_allclose(stat["ic"], [1., -1.], atol=1e-6)
        np.testing.assert_allclose(stat["high"], [.2, -.2])
        np.testing.assert_allclose(stat["q1"], [.045, .445])
        np.testing.assert_allclose(stat["size_adj"], 0., atol=1.e-7)
        x[5, 0] = np.nan
        self.assertAlmostEqual(rank_ic(x, y)[0], 1., places=5)

    def test_joint_ranges_are_shared(self):
        p = pd.DataFrame(np.random.default_rng(19).normal(size=(50, 3)))
        result = bounds(p)
        self.assertTrue(result.adjusted_p.between(0, 1).all())
        self.assertAlmostEqual((result.sim_hi - result.sim_lo).std(), 0.)
        p.iloc[3, 1] = np.nan
        with self.assertRaises(ValueError):
            bounds(p)


if __name__ == "__main__":
    unittest.main()
