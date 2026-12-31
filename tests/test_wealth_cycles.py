import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.wealth.cycles import (
    _bh,
    _calendar_embedding,
    _local_peaks,
    remove_calendar_seasonality,
    resample_monthly,
    windowed_psd,
)


class SpectralFunctionTests(unittest.TestCase):
    def test_sine_period_is_recovered_after_compensation(self):
        n = 512
        t = np.arange(n, dtype=float)
        period = 32.0
        x = np.sin(2 * np.pi * t / period) + 0.3 * np.linspace(-1, 1, n)
        f, p, meta = windowed_psd(x)
        peaks = _local_peaks(f, p, min_period=16, max_period=64, n_samples=n, top_k=1)
        self.assertTrue(peaks)
        self.assertAlmostEqual(peaks[0]["period"], period, delta=1.0)
        self.assertEqual(meta["window"], "hann")
        self.assertGreater(meta["window_power"], 0)
        self.assertGreaterEqual(meta["nfft"], n)

    def test_calendar_compensation_recovers_weekly_period(self):
        dates = pd.bdate_range("2025-01-01", periods=130)
        start = dates[0]
        t = (dates - start).days.to_numpy(dtype=float)
        observed = pd.DataFrame({"date": dates, "value": np.sin(2 * np.pi * t / 7.0)})
        expected = pd.bdate_range("2025-01-01", periods=130)
        # Simulate one missing trading day; it must be interpolated, not dropped.
        missing_day = expected[70]
        observed = observed[observed["date"] != missing_day]
        arr, filled, pos, all_days, missing = _calendar_embedding(
            observed["date"], observed["value"], expected
        )
        self.assertEqual(len(missing), 1)
        self.assertEqual(str(missing[0].date()), str(missing_day.date()))
        self.assertTrue(np.isfinite(arr).all())
        # weekend positions are zero-return compensation
        weekend = all_days.dayofweek >= 5
        self.assertTrue(np.all(arr[weekend] == 0.0))
        f, p, _ = windowed_psd(arr)
        peaks = _local_peaks(f, p, min_period=4, max_period=12, n_samples=len(arr), top_k=1)
        self.assertTrue(peaks)
        self.assertAlmostEqual(peaks[0]["period"], 7.0, delta=0.5)

    def test_weekday_effect_is_removed(self):
        dates = pd.bdate_range("2025-01-01", periods=100)
        dow = pd.Series(dates).dt.dayofweek.to_numpy()
        effect = np.array([0.0, 0.01, 0.02, -0.01, -0.02])[dow]
        adjusted = remove_calendar_seasonality(effect, dates)
        means = pd.Series(adjusted).groupby(pd.Series(dates).dt.dayofweek.to_numpy()).mean()
        self.assertLess(float(means.abs().max()), 1e-10)

    def test_monthly_resampling_is_uniform(self):
        dates = pd.date_range("2019-01-31", periods=24, freq="ME")
        values = np.arange(len(dates), dtype=float)
        y, grid, meta = resample_monthly(dates, values)
        diffs = np.diff(grid)
        self.assertGreater(len(y), 20)
        self.assertTrue(np.allclose(diffs, 365.25 / 12.0))
        self.assertEqual(meta["n_obs"], len(dates))
        self.assertEqual(meta["n_uniform"], len(y))

    def test_bh_values_are_bounded(self):
        q = _bh([0.001, 0.01, 0.04, 0.03, 0.5])
        self.assertEqual(len(q), 5)
        self.assertTrue(np.all(q >= 0))
        self.assertTrue(np.all(q <= 1))
        self.assertLessEqual(q[0], 0.005 + 1e-12)


class SpectralOutputTests(unittest.TestCase):
    def test_summary_records_compensation_and_caveats(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "wealth" / "spectral_summary.json"
        if not path.exists():
            self.skipTest("spectral summary absent")
        s = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(s["schema"], "wealth_spectral_v1")
        self.assertGreaterEqual(len(s["compensation"]), 5)
        self.assertGreaterEqual(len(s["series"]), 10)
        self.assertIn("n_boot", s["method"])
        self.assertIn("daily", s)
        self.assertIn("monthly", s)
        self.assertTrue(all("p_boot" in x for x in s["series"]))
        self.assertTrue(all("q_bh" in x for x in s["series"]))


if __name__ == "__main__":
    unittest.main()
