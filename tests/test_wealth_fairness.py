import unittest

import numpy as np

from quantlab.wealth.fairness import (
    cancel_to_trade_ratio,
    effective_spread_bps,
    fill_rate,
    latency_gap_ms,
    latency_percentiles,
    order_to_trade_ratio,
    price_impact_bps,
    quoted_spread_bps,
)


class FairnessMetricTests(unittest.TestCase):
    def test_spread_and_impact(self):
        self.assertAlmostEqual(quoted_spread_bps(99.9, 100.1), 20.0)
        self.assertAlmostEqual(effective_spread_bps(100.05, 100.0), 10.0)
        self.assertAlmostEqual(effective_spread_bps(99.95, 100.0), 10.0)
        self.assertAlmostEqual(price_impact_bps(100.0, 100.1), 10.0)
        self.assertAlmostEqual(price_impact_bps(100.0, 99.9), -10.0)

    def test_order_and_fill_metrics(self):
        self.assertAlmostEqual(cancel_to_trade_ratio(10, 2), 5.0)
        self.assertAlmostEqual(order_to_trade_ratio(20, 2), 10.0)
        self.assertAlmostEqual(fill_rate(95, 100), 0.95)
        with self.assertRaises(ValueError):
            fill_rate(1, 0)

    def test_latency_distribution_and_gap(self):
        d = latency_percentiles([1, 2, 3, 4, 5])
        self.assertEqual(d["n"], 5)
        self.assertAlmostEqual(d["p50"], 3.0)
        self.assertAlmostEqual(d["p99"], 4.96)
        gap = latency_gap_ms([2, 3, 4], [4, 6, 8])
        self.assertAlmostEqual(gap["p50_gap"], 3.0)
        self.assertGreater(gap["p90_gap"], 0)

    def test_bad_inputs_rejected(self):
        with self.assertRaises(ValueError):
            quoted_spread_bps(100, 99)
        with self.assertRaises(ValueError):
            effective_spread_bps(100, 0)
        with self.assertRaises(ValueError):
            cancel_to_trade_ratio(1, 0)
        with self.assertRaises(ValueError):
            latency_gap_ms([], [1])


if __name__ == "__main__":
    unittest.main()
