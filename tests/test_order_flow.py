import unittest
from datetime import date

import numpy as np
import pandas as pd

from quantlab.intraday.order_flow import (
    SESSIONS, book_grid, contribution, forward_labels, quote_features, sample, tape_windows,
)


def quotes(n=150):
    time = 34200 + 3 * np.arange(n)
    d = {"ticker": "002130", "time_ms": time * 1000}
    for level in range(1, 11):
        for side, sign in (("bid", -1), ("ask", 1)):
            d[f"{side}_price_{level}_x10000"] = 100000 + 100 * sign * level + np.arange(n) * 100
            d[f"{side}_volume_{level}"] = np.full(n, 300 if side == "bid" else 200)
    return pd.DataFrame(d)


class FlowTests(unittest.TestCase):
    def test_rank_queue_event_signs_and_gap(self):
        actual = contribution([10,10,11,10,10,10,10,10], [12,12,12,12,11,12,12,12],
                              [5,8,4,5,5,5,0,5], [6,5,5,5,3,8,7,4])
        np.testing.assert_allclose(actual, [np.nan,4,4,-4,-3,3,np.nan,np.nan])
        with self.assertRaises(ValueError):
            contribution([1],[2],[1,3],[2])

    def test_missing_and_duplicate_break_chain(self):
        q = quotes()
        q.loc[35, "bid_price_2_x10000"] = q.loc[35, "bid_price_1_x10000"]
        q = pd.concat([q.drop(index=15), q.iloc[[60]]])
        out = quote_features(book_grid(q, *SESSIONS[0]))
        self.assertTrue(np.isnan(out.obi1.iloc[15]) and np.isnan(out.obi1.iloc[60]))
        for i in (15, 60):
            self.assertTrue(np.isnan(out.ofi30_1.iloc[i+10]))
            self.assertAlmostEqual(out.ofi30_1.iloc[i+11], 20.)
        self.assertTrue(np.isfinite(out.ofi30_1.iloc[35]))
        self.assertTrue(np.isnan(out.ofi30_2.iloc[35]))
        self.assertTrue(np.isnan(out.obi10.iloc[35]))
        self.assertAlmostEqual(out.obi1.iloc[35], .2)

    def test_lag_and_no_future_features(self):
        q = quotes()
        book = book_grid(q, *SESSIONS[0])
        x = quote_features(book)
        y = forward_labels(book)
        self.assertAlmostEqual(y.future_3_60.iloc[100], 10000 * 2000 / 110100)
        self.assertAlmostEqual(y.buy_3_60.iloc[100], -y.sell_3_60.iloc[100])
        q.loc[101:, "bid_volume_1"] = 5
        q.loc[101:, "ask_price_1_x10000"] += 10
        changed = book_grid(q, *SESSIONS[0])
        pd.testing.assert_frame_equal(x.iloc[:101], quote_features(changed).iloc[:101])
        self.assertTrue(np.isnan(forward_labels(changed).buy_3_60.iloc[100]))
        self.assertTrue(np.isnan(y.future_3_60.iloc[129]))

    def test_strict_preclock_trade_window(self):
        tape = pd.DataFrame({"time_s": [100, 159, 160], "volume": [300, 100, 500],
                             "side": ["B", "S", "S"], "price_x10000": [1000, 500, 1200]})
        side, px, size = tape_windows(tape, np.array([100, 200]), 60)
        np.testing.assert_allclose(side, [.5, np.nan])
        np.testing.assert_allclose(px, [875, np.nan])
        np.testing.assert_array_equal(size, [400, 0])
        with self.assertRaises(ValueError):
            tape_windows(tape.iloc[::-1], np.array([100]), 60)

    def test_no_lunch_or_auction_carry(self):
        full = quotes(2400)
        afternoon = quotes(2340)
        afternoon["time_ms"] += 12600000
        frame = pd.concat([full, afternoon])
        days = sample(frame, None, date(2026, 4, 1))
        self.assertEqual(len(days), 454)
        self.assertTrue(days.query("time_s >= 41340 and time_s < 41400").future_3_60.isna().all())
        self.assertEqual(days.query("time_s >= 46800").time_s.min(), 47100)
        self.assertTrue(days.query("time_s >= 53760").future_3_60.isna().all())
        with self.assertRaises(ValueError):
            sample(frame, None, date(2026, 12, 11))
        frame.loc[0, "time_ms"] += 1
        with self.assertRaises(ValueError):
            book_grid(frame, *SESSIONS[0])


if __name__ == "__main__":
    unittest.main()
