import unittest

import numpy as np
import pandas as pd
import torch

from quantlab.crossmarket.forecast import StateGate, environment, equal_clock, ranked, ridge, stratified
from quantlab.crossmarket.predictive import PREDICTORS, aggregate


class ForecastTests(unittest.TestCase):
    def test_balanced_sample_and_weights(self):
        t = np.repeat([10,20,30], [8,16,24])
        subset = stratified(t, limit=12)
        np.testing.assert_array_equal(np.unique(t[subset], return_counts=True)[1], [8,12,12])
        w = equal_clock(t)
        np.testing.assert_allclose([w[t==k].sum() for k in [10,20,30]], np.full(3, 1/3))
        np.testing.assert_array_equal(stratified(t, limit=12), subset)

    def test_ranks_do_not_use_subsequent_clocks(self):
        times = np.repeat([10,20], 5)
        values = np.arange(20).reshape(-1,2)
        start = ranked(times, values)
        np.testing.assert_allclose(start[:5].sum(axis=0), 0., atol=1.e-6)
        values[5:] *= -1000
        np.testing.assert_array_equal(ranked(times, values)[:5], start[:5])
        with self.assertRaises(ValueError):
            ranked(times, values[:-1])

    def test_gate_state_is_synchronous(self):
        t = np.repeat([0,1], 40)
        sid = np.tile(np.arange(40), 2)
        x = np.tile(np.linspace(-.99,.99,40), 2)
        data = pd.DataFrame(dict(t=t, sid=sid, size=x, trend20=x, quiet=-x))
        raw = data[["t","sid"]].assign(calm=-.02, uptrend=x>0, shock=x*.01)
        env = environment(data, raw)
        raw.loc[40:, "shock"] *= -3
        self.assertTrue(environment(data, raw).loc[0].equals(env.loc[0]))
        self.assertFalse(environment(data, raw).loc[1].equals(env.loc[1]))
        with self.assertRaises(ValueError):
            environment(data, raw.iloc[::-1])
        torch.manual_seed(12)
        model = StateGate(10, 8).eval()
        stock = torch.rand(11,10)
        state = torch.rand(11,8)
        initial = model(stock, state).detach().numpy()
        state[-1] *= 100
        np.testing.assert_allclose(initial[:-1], model(stock,state).detach().numpy()[:-1])

    def test_no_implicit_test_scaling(self):
        x = np.array([[-.3],[.3],[-.5],[.5]])
        y = x[:,0].copy()
        t = np.array([0,0,1,1])
        test = np.array([[.7],[.1]])
        expected = ridge(x,y,t,test)
        test[1] = 100
        actual = ridge(x,y,t,test)
        self.assertEqual(expected[0], actual[0])
        self.assertGreater(expected[0], 0)
        self.assertLess(expected[0], .7)

    def test_increment_is_paired_on_dates(self):
        dates = pd.date_range("2020-01-01", periods=24, freq="MS")
        rows = pd.DataFrame([(d,k,20,j*.01,j*.02,.0) for d in dates for j,k in enumerate(PREDICTORS)],
                            columns=["date","model","horizon","ic","high","size_adj"])
        _, pairs = aggregate(rows)
        r = pairs.query("model=='ridge' and control=='daily' and metric=='high'").iloc[0]
        self.assertAlmostEqual(r.delta, .02)
        self.assertAlmostEqual(r.hi, .02)


if __name__ == "__main__":
    unittest.main()
