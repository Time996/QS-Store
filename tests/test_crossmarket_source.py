import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantlab.crossmarket.opening import diagnostic, sort_day
from quantlab.crossmarket.source import Market, bar_prices, capital


class CrossSourceTests(unittest.TestCase):
    def test_exact_minute_trade_bit_and_zero_quote(self):
        px = np.arange(49, dtype=np.int32)[None, :] + 1000
        px[0, 12] = 0
        delta = np.diff(px, prepend=0, axis=1)
        quotes = bar_prices(delta, np.array([2**49 - 1 - 2**8], dtype=np.uint64))
        self.assertAlmostEqual(quotes["p1000"][0], 10.06)
        self.assertTrue(np.isnan(quotes["p1010"][0]))
        self.assertTrue(np.isnan(quotes["p1030"][0]))
        self.assertAlmostEqual(quotes["p1500"][0], 10.48)

    def test_cap_inference_and_missing_turnover(self):
        reported = np.array([9900., np.nan, 0.])
        cap, estimated = capital(np.full(3, 10.), np.full(3, 30.), np.array([3., 3., 0.]), reported)
        np.testing.assert_allclose(cap, [9900., 10000., np.nan])
        np.testing.assert_array_equal(estimated, [False, True, False])

    def test_snapshot_integrity_and_missing_state(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            days = pd.bdate_range("2024-01-01", periods=7)
            names = pd.Index(["SH600001", "SZ000001"])
            m = Market(temp, "w+", days, names)
            self.assertTrue((m.st == 2).all())
            m.close[0, 0] = 10.
            with self.assertRaises(ValueError):
                m.coordinates(days[[0, 0]], [names[0], names[0]])
            m.finalize({})
            restored = Market(temp)
            restored.verify()
            self.assertEqual(restored.close[0, 0], 10.)
            self.assertTrue(np.isnan(restored.close[-1, -1]))
            with (Path(temp) / "close.npy").open("ab") as out:
                out.write(b"test")
            with self.assertRaises(ValueError):
                restored.verify()

    def test_formation_does_not_exclude_unobserved_later_prices(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            names = pd.Index([f"BJ{920000+i}" for i in range(40)])
            m = Market(temp, "w+", pd.bdate_range("2024-01-01", periods=2), names)
            m.p935[:] = m.p1010[:] = m.p1430[:] = 10.
            m.p1000[:] = np.arange(len(names)) * .01 + 10
            before = diagnostic(m, "BJ")
            m.p1430[:, -1] = np.nan
            after = diagnostic(m, "BJ")
            self.assertEqual(after.observed.sum(), 80)
            self.assertEqual(after.marked.sum(), 78)
            pd.testing.assert_series_equal(before.formation_bp, after.formation_bp)
            self.assertTrue(sort_day(pd.DataFrame([[1.] * 29])).isna().all().all())


if __name__ == "__main__":
    unittest.main()
