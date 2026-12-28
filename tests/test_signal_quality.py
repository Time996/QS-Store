import unittest
import numpy as np
from quantlab.signal_quality import load_orders, consensus, evaluate, sharpe, RF


class QualityTests(unittest.TestCase):
    def test_no_future_input(self):
        d=load_orders()
        signal=consensus(d)
        d['later']=0
        np.testing.assert_array_equal(signal,consensus(d))
        d['flat_return']=.003
        d['memory_return']=-.003
        self.assertFalse(consensus(d).any())

    def test_sharpe(self):
        self.assertTrue(np.isnan(sharpe([.001,.001])))
        self.assertAlmostEqual(float(sharpe([RF+.01,RF-.01])),0)

    def test_paired(self):
        directions,stats,daily=evaluate(load_orders())
        self.assertTrue((directions.groupby('model').coverage.sum()<=1).all())
        for row in stats.itertuples():
            series=daily[(daily.model==row.model)&(daily.bp==row.bp)]
            self.assertAlmostEqual((1+series.net).prod()-1,row.total)
            self.assertAlmostEqual(float(sharpe(series.net)),row.sharpe)
