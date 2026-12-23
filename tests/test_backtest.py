from __future__ import annotations

import copy
import unittest

import numpy as np
import pandas as pd

from quantlab.backtest import compute_performance_metrics, run_backtest
from quantlab.scoring import FactorModel


def make_synthetic_model():
    dates = pd.bdate_range("2023-01-02", periods=330)
    n = len(dates)
    base_a = 1.0 + 0.0012 * np.arange(n) + 0.015 * np.sin(np.arange(n) / 9.0)
    base_b = 1.0 + 0.0003 * np.arange(n) + 0.008 * np.cos(np.arange(n) / 11.0)
    base_idx = 1.0 + 0.0010 * np.arange(n) + 0.004 * np.sin(np.arange(n) / 17.0)
    close = pd.DataFrame({"A": base_a, "B": base_b}, index=dates)
    amount = pd.DataFrame(1e8, index=dates, columns=["A", "B"])
    volume = pd.DataFrame(1e6, index=dates, columns=["A", "B"])
    shares = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
    index_close = pd.DataFrame({"IDX": base_idx}, index=dates)
    instruments = pd.DataFrame(
        {
            "name": ["ETF A", "ETF B"],
            "asset_type": ["etf", "etf"],
            "exchange": ["SH", "SH"],
            "sector": ["测试主题", "测试主题"],
        },
        index=["A", "B"],
    )
    frames = {
        "dates": dates,
        "close_raw": close,
        "amount": amount,
        "volume": volume,
        "shares": shares,
        "index_close": index_close,
        "fundamentals": pd.DataFrame(),
        "valuations": {},
        "instruments": instruments,
    }
    settings = {
        "universe": {
            "name": "synthetic",
            "benchmark": {"symbol": "A", "name": "ETF A", "asset_type": "etf"},
            "regime_index": "IDX",
            "indices": [{"code": "IDX", "name": "Test Index"}],
            "etfs": [
                {"symbol": "A", "name": "ETF A", "theme": "测试主题"},
                {"symbol": "B", "name": "ETF B", "theme": "测试主题"},
            ],
            "stocks": [],
        },
        "strategy": {
            "scoring": {
                "min_history_days": 3,
                "min_avg_amount_20d_cny": 1_000_000,
                "valuation_window_days": 60,
                "valuation_min_obs": 5,
                "min_dimension_coverage": 0.5,
                "min_total_coverage": 0.75,
                "score_threshold": 50,
                "dimensions": {
                    "trend": {
                        "label": "趋势动量",
                        "factors": {
                            "ret_20": {"weight": 1.0, "direction": 1, "kind": "cross_section"}
                        },
                    },
                    "macro": {
                        "label": "宏观环境",
                        "factors": {
                            "regime_score": {"weight": 1.0, "direction": 1, "kind": "direct"}
                        },
                    },
                },
                "asset_types": {
                    "etf": {"label": "A股ETF", "weights": {"trend": 0.5, "macro": 0.5}}
                },
            },
            "regime": {
                "index": "IDX",
                "weights": {"trend200": 0.30, "mom60": 0.25, "breadth60": 0.25, "vol20": 0.20},
                "thresholds": {"risk_on": 55, "risk_off": 45},
                "exposure": {"risk_on": 1.0, "neutral": 0.65, "risk_off": 0.25},
                "labels": {"risk_on": "进攻", "neutral": "均衡", "risk_off": "防御"},
                "percentile_window_days": 100,
                "percentile_min_obs": 30,
            },
            "backtest": {
                "start_date": dates[230].strftime("%Y-%m-%d"),
                "out_of_sample_start": dates[285].strftime("%Y-%m-%d"),
                "initial_capital": 1_000_000,
                "commission_bps": 0.0,
                "slippage_bps": 0.0,
                "stock_stamp_duty_bps_sell": 0.0,
                "risk_free_rate": 0.0,
            },
            "sync": {},
            "report": {},
        },
    }
    model = FactorModel(settings, frames)
    strategy = {
        "label": "测试策略",
        "asset_type": "etf",
        "top_n": 1,
        "min_score": 50,
        "max_weight": 1.0,
        "weighting": "equal",
    }
    return model, settings["strategy"]["backtest"], strategy


class BacktestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model, self.backtest_cfg, self.strategy = make_synthetic_model()
        self.dates = list(self.model.dates)

    def test_signal_execution_is_next_trading_day_and_no_early_exposure(self) -> None:
        result = run_backtest(
            self.model, "test", self.strategy, self.backtest_cfg
        )
        self.assertGreater(len(result["trades"]), 0)
        # Before the first execution the portfolio holds only cash.
        first_exec = result["rebalances"][0]["date"]
        pre = [row for row in result["equity"] if row["date"] < first_exec]
        self.assertTrue(all(abs(row["strategy"] - 1.0) < 1e-12 for row in pre))
        self.assertTrue(all(abs(row["exposure"]) < 1e-12 for row in pre))
        for rebalance in result["rebalances"]:
            signal = pd.Timestamp(rebalance["signal_date"])
            execution = pd.Timestamp(rebalance["date"])
            pos = self.dates.index(signal)
            self.assertEqual(self.dates[pos + 1], execution)
            # Signal date must be the final trading day of its week in the calendar.
            week_key = signal.to_period("W-FRI")
            same_week = [d for d in self.dates if d.to_period("W-FRI") == week_key]
            self.assertEqual(max(same_week), signal)
        execution_dates = {row["date"] for row in result["rebalances"]}
        for trade in result["trades"]:
            self.assertIn(trade["date"], execution_dates)
        self.assertLessEqual(max(row["exposure"] for row in result["equity"]), 1.0 + 1e-9)

    def test_costs_reduce_equity_and_are_accounted(self) -> None:
        free = run_backtest(self.model, "test", self.strategy, self.backtest_cfg)
        cfg = copy.deepcopy(self.backtest_cfg)
        cfg["commission_bps"] = 10.0
        cfg["slippage_bps"] = 0.0
        costly = run_backtest(self.model, "test", self.strategy, cfg)
        self.assertGreater(costly["summary"]["total_cost"], 0)
        self.assertLess(
            costly["equity"][-1]["strategy"], free["equity"][-1]["strategy"]
        )
        first = costly["rebalances"][0]
        expected = first["trade_value"] * 10.0 / 10000.0
        self.assertAlmostEqual(first["cost"], expected, places=6)

    def test_metrics_sanity(self) -> None:
        result = run_backtest(self.model, "test", self.strategy, self.backtest_cfg)
        full = result["metrics"]["full"]
        self.assertIn("annual_turnover", full)
        self.assertGreaterEqual(full["annual_turnover"], 0.0)
        self.assertLess(full["annual_turnover"], 100.0)
        self.assertLessEqual(full["max_drawdown"], 0.0)
        self.assertIsNotNone(result["metrics"].get("out_of_sample"))
        self.assertAlmostEqual(
            result["equity"][0]["strategy"], 1.0, places=10
        )

    def test_in_sample_and_out_of_sample_compound_to_full(self) -> None:
        result = run_backtest(self.model, "test", self.strategy, self.backtest_cfg)
        full = result["metrics"]["full"]["total_return"]
        ins = result["metrics"]["in_sample"]["total_return"]
        oos = result["metrics"]["out_of_sample"]["total_return"]
        self.assertAlmostEqual((1.0 + ins) * (1.0 + oos), 1.0 + full, places=9)
        b_full = result["benchmark_metrics"]["full"]["total_return"]
        b_ins = result["benchmark_metrics"]["in_sample"]["total_return"]
        b_oos = result["benchmark_metrics"]["out_of_sample"]["total_return"]
        self.assertAlmostEqual((1.0 + b_ins) * (1.0 + b_oos), 1.0 + b_full, places=9)

    def test_performance_metrics_known_values(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=253)
        equity = pd.Series(np.linspace(1.0, 2.0, len(dates)), index=dates)
        metrics = compute_performance_metrics(equity, risk_free_rate=0.0)
        self.assertAlmostEqual(metrics["total_return"], 1.0)
        self.assertGreater(metrics["cagr"], 0.99)
        self.assertAlmostEqual(metrics["max_drawdown"], 0.0)
        self.assertIsNone(metrics["beta"])
        flat = compute_performance_metrics(
            pd.Series(1.0, index=dates), risk_free_rate=0.0
        )
        self.assertAlmostEqual(flat["total_return"], 0.0)


if __name__ == "__main__":
    unittest.main()
