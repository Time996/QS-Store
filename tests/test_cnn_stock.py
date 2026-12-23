from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from quantlab.cnn_stock import StockCNN, _block_ic, _eq_metrics, _metrics_reg, _weekly_backtest, spearman


class CNNStockTests(unittest.TestCase):
    def test_cnn_forward_shape_and_params(self) -> None:
        model = StockCNN.build(38)
        x = torch.randn(4, 38, 60)
        out = model(x)
        self.assertEqual(tuple(out.shape), (4,))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 15297)

    def test_regression_metrics_and_block_ic(self) -> None:
        p = np.arange(1.0, 11.0)
        a = 2.0 * p
        m = _metrics_reg(p, a)
        self.assertAlmostEqual(m["spearman"], 1.0)
        self.assertAlmostEqual(m["direction_accuracy"], 1.0)
        self.assertLess(m["r2"], 0.0)  # monotonic but not calibrated
        self.assertAlmostEqual(_metrics_reg(a, a)["r2"], 1.0)
        self.assertTrue(np.isfinite(_block_ic(p, a, 2)["spearman"]))
        self.assertAlmostEqual(spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]), -1.0)

    def test_backtest_has_one_day_lag_and_costs(self) -> None:
        dates = pd.bdate_range("2025-01-01", periods=15)
        close = pd.Series(np.linspace(10, 11.4, 15), index=dates)
        mkt = pd.Series(np.linspace(1.0, 1.02, 15), index=dates)
        pred = {d.strftime("%Y-%m-%d"): 0.01 for d in dates[:10]}
        eq, row = _weekly_backtest(dates[:10], pred, dates, close, mkt, threshold=0.0)
        self.assertFalse(eq.empty)
        self.assertEqual(row["start"], dates[1].strftime("%Y-%m-%d"))  # t signal -> t+1 close
        self.assertEqual(row["switches"], 1)
        self.assertGreater(row["exposure_pct"], 0)
        self.assertIn("cnn_strategy", eq.columns)
        self.assertIn("buy_hold", eq.columns)
        self.assertIn("csi300", eq.columns)
        self.assertTrue((eq["cnn_strategy"] < eq["buy_hold"] + 1e-9).all())
        em = _eq_metrics(eq["cnn_strategy"])
        self.assertIsNotNone(em["total_return"])


if __name__ == "__main__":
    unittest.main()
