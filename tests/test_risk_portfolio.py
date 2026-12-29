"""Tests for risk / portfolio / execution / evaluation / walk-forward standard layer."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.execution.costs import CostModel, impact_bps, linear_bps, max_trade_value, trade_cost
from quantlab.evaluation.metrics import deflated_sharpe_ratio, max_drawdown, newey_west_t, sharpe
from quantlab.walkforward.walkforward import expanding_walkforward_splits
from quantlab.portfolio.optimizer import optimize


class DummyRisk:
    def __init__(self):
        self.exposure = pd.DataFrame(
            {"ind:A": [1, 1, 1, 0, 0, 0], "ind:B": [0, 0, 0, 1, 1, 1], "size": [0.5, -0.2, -0.3, 0.2, -0.1, -0.1]},
            index=list("abcdef"),
        )
        self.factor_cov = np.diag([0.002, 0.002, 0.001])
        self.specific_var = pd.Series(0.01, index=list("abcdef"))
        self.industry = pd.Series(["A", "A", "A", "B", "B", "B"], index=list("abcdef"))


class RiskPortfolioTests(unittest.TestCase):
    def test_costs(self):
        m = CostModel()
        self.assertEqual(linear_bps("buy", m), 7.5)
        self.assertEqual(linear_bps("sell", m), 12.5)
        self.assertGreater(impact_bps(1e8, 1e9, m), 0)
        self.assertAlmostEqual(max_trade_value(1e9, m), 1e8)
        c = trade_cost(5e7, 1e9, "buy", m)
        self.assertTrue(c["capacity_ok"])
        self.assertAlmostEqual(c["total_cost_cny"], 5e7 * c["total_bps"] / 10000, delta=50)

    def test_metrics_and_walkforward(self):
        nav = np.array([1.0, 1.1, 0.99, 1.2, 1.05])
        self.assertLess(max_drawdown(nav), 0)
        self.assertTrue(np.isfinite(sharpe([0.01, -0.005, 0.02, 0.003], 12)))
        self.assertTrue(np.isfinite(newey_west_t([0.01, -0.005, 0.02, 0.003, 0.001, 0.0], 2)))
        dsr = deflated_sharpe_ratio([0.01, -0.005, 0.02, 0.003, 0.001, 0.0], n_trials=10)
        self.assertTrue(0 <= dsr["dsr"] <= 1)
        dates = [f"2020-{m:02d}-28" for m in range(1, 13)] + [f"2021-{m:02d}-28" for m in range(1, 13)]
        sp = expanding_walkforward_splits(dates, n_splits=3, min_train=10, embargo=1)
        self.assertEqual(len(sp), 3)
        for s in sp:
            self.assertLess(s["train_dates"][-1], s["test_dates"][0])

    def test_optimizer_constraints(self):
        alpha = pd.Series([0.01, 0.009, 0.008, 0.007, 0.004, 0.002], index=list("abcdef"))
        risk = DummyRisk()
        current = pd.Series([1 / 3] * 3, index=list("abc"))
        res = optimize(alpha, risk, current=current, max_weight=0.4, industry_cap=0.8, turnover_cap=0.25, risk_aversion=1.0)
        self.assertTrue(res.success, res.message)
        w = res.weights
        self.assertAlmostEqual(float(w.sum()), 1.0, places=5)
        self.assertLessEqual(float(w.max()), 0.4 + 1e-6)
        self.assertLessEqual(res.diagnostics["one_way_turnover"], 0.25 + 1e-5)
        self.assertTrue((w >= -1e-8).all())

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/"data_lake/factors/fullA_v2/factor_panel.parquet").exists(),
                         "external fullA_v2 archive absent")
    def test_real_barra_lite(self):
        from quantlab.risk import fit_risk_model
        m = fit_risk_model("2026-10-30")
        self.assertGreater(len(m.exposure), 3000)
        self.assertEqual(len(m.factor_names), len(m.industries) + len(m.style_names))
        w = pd.Series(1 / 30, index=m.exposure.index[:30])
        self.assertGreater(m.predict_vol(w), 0.01)


if __name__ == "__main__":
    unittest.main()
