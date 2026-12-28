"""Fast unit tests for paper-factor linear alpha helpers."""
import unittest

import numpy as np

from quantlab.alpha.linear import FEATURES, fit_ridge, predict_ridge


class AlphaLinearTests(unittest.TestCase):
    def test_ridge_shapes(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, len(FEATURES))); y = X[:, 0] * 0.01 - X[:, 1] * 0.005 + rng.normal(scale=0.001, size=200)
        beta = fit_ridge(X, y, lam=1.0)
        pred = predict_ridge(beta, X[:10])
        self.assertEqual(len(beta), len(FEATURES) + 1)
        self.assertEqual(pred.shape, (10,))
        self.assertTrue(np.isfinite(pred).all())


if __name__ == "__main__":
    unittest.main()
