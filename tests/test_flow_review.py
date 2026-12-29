import unittest

import numpy as np
import pandas as pd

from quantlab.intraday.flow_review import (
    aligned, compare, equal_days, execution_metrics, feature_sets, metrics, ridge,
)


class FlowReviewTests(unittest.TestCase):
    def test_day_weights_and_dates(self):
        np.testing.assert_allclose(equal_days([0, 0, 0, 1]), [1/6, 1/6, 1/6, .5])
        with self.assertRaises(ValueError):
            equal_days([])
        y = pd.DataFrame({"date": pd.to_datetime(["2026-07-16", "2026-07-17", "2026-07-17"]),
                          "ticker": "002130", "time_s": [36000, 36000, 41370],
                          "x": [1., 2., 3.], "future_3_60": [0., 1., 2.]})
        train, test, n = aligned(y, ["x"], "future_3_60", 3, 60)
        self.assertEqual(len(train), 1)
        self.assertEqual(test.index.tolist(), [1])
        self.assertEqual(n.grid.sum(), 2)

    def test_no_target_shortcut(self):
        for tape in (False, True):
            for features in feature_sets(tape, True).values():
                self.assertNotIn("past60", features)
            for features in feature_sets(tape).values():
                self.assertFalse(any(x.startswith(("future_", "sell_", "buy_", "vwap_")) for x in features))
        train = pd.DataFrame(dict(date=[0, 0, 1, 1], x=[1., 2., 3., 5.], y=[1., 2., 1., -2.]))
        test = train.assign(date=2)
        score = ridge(train, test, "y", ["x"])
        altered = test.assign(y=1.e8)
        altered.loc[3, "x"] = 1.e8
        other = ridge(train, altered, "y", ["x"])
        np.testing.assert_array_equal(other[:3], score[:3])
        doubled = pd.concat([train, train[train.date == 0]])
        np.testing.assert_allclose(ridge(doubled, test, "y", ["x"]), score)
        with self.assertRaises(ValueError):
            ridge(train, train, "y", ["x"])
        with self.assertRaises(ValueError):
            ridge(train, test, "y", ["y"])

    def test_waiting_for_own_sale_not_shorting(self):
        frame = pd.DataFrame(dict(ticker="002130", buy_3_60=[10., -5., np.nan],
                                  sell_3_60=[-12., 4., -100.], vwap_3_60=[8., -2., np.nan]))
        s = execution_metrics(frame, np.array([1., -1., 1.]), "_3_60")
        self.assertEqual(s["quotes"], 2)
        self.assertEqual(s["buy_bp"], 2.5)
        self.assertEqual(s["sell_bp"], 6.)
        self.assertEqual(s["equal_bp"], 4.25)
        self.assertEqual(s["penalty_1bp"], 3.75)
        self.assertEqual(s["vwap_bp"], 2.5)
        self.assertEqual(s["versus_split_bp"], 3.875)
        self.assertEqual(execution_metrics(frame, np.zeros(3), "_3_60")["equal_bp"], 0.)

    def test_daily_not_independent_clocks(self):
        frame = pd.DataFrame(dict(ticker="002130", date=[0, 0, 0, 1, 1], price=[1., 1., 0., 5., -5.]))
        forecasts = pd.DataFrame(dict(base=[0.] * 5, model=[1., 1., 1., 0., 0.]))
        daily = metrics(frame, forecasts, "price", "")
        out = compare(daily).set_index("method")
        self.assertEqual(out.days.model, 2)
        self.assertEqual(out.moves.model, 4)
        self.assertAlmostEqual(out.improvement.model, 1 - (1/3 + 25)/(2/3 + 25))
        self.assertEqual(out.won.model, 1)
        with self.assertRaises(ValueError):
            metrics(frame, forecasts.iloc[::-1], "price", "")


if __name__ == "__main__":
    unittest.main()
