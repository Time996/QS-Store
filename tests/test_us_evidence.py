import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.us_evidence import (
    WEIGHTS, fragility, lagged_context, legs, metrics, monthly_panel, paired_gaps, paired_inference,
)
from quantlab.crossmarket.us_source import DECILES, LAGS, MANIFEST, _archive, common_panel, parse_archive


def archive():
    spec = {"vintage": "202610", "sample": "monthly", "horizon": "1_0",
            "first": "202001", "last": "202002", "observations": 2}
    header = "," + ",".join(DECILES)
    data = ["202610 CRSP database", "constructed monthly. PRIOR_RET is from - 1 to - 1.",
            "Aerage Value Weighted Returns -- Monthly", header, "202001" + ",1" * 10,
            "202002" + ",-2" * 10, "", "Average Equal Weighted Returns -- Monthly", header,
            "202001" + ",3" * 10, "202002" + ",4" * 10, "", "Average Value Weighted Returns -- Annual",
            header, "2020" + ",95" * 10]
    return data, spec


def sample(index):
    panel = pd.DataFrame(index=index)
    panel["market"] = 0.01
    for horizon in LAGS:
        for weight in WEIGHTS:
            winner, other = legs(horizon, weight)
            panel[winner], panel[other] = 0.02, -0.01
    panel.attrs["frequency"] = "daily"
    return panel


class SourceTests(unittest.TestCase):
    def test_pinned_archives_and_reject_revised_file(self):
        with MANIFEST.open(encoding="utf8") as handle:
            specs = list(csv.DictReader(handle))
        self.assertEqual(len(set(r["sha256"] for r in specs)), 11)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / specs[0]["file"]).write_bytes(b"revised")
            with self.assertRaisesRegex(ValueError, "Release mismatch"):
                _archive(directory, specs[0], download=False)

    def test_actual_labels_weights_percent_and_no_annual_rows(self):
        data, spec = archive()
        frame = parse_archive(data, spec)
        self.assertEqual(frame.shape, (2, 20))
        self.assertEqual(frame.index[-1], pd.Timestamp("2020-02-29"))
        self.assertAlmostEqual(frame.iloc[-1]["1_0_EW_D1"], .04)
        self.assertAlmostEqual(frame.iloc[-1]["1_0_VW_D10"], -.02)
        data[1] = data[1].replace("- 1 to", "- 20 to")
        with self.assertRaisesRegex(ValueError, "horizon"):
            parse_archive(data, spec)

    def test_bad_columns_misaligned_legs_and_duplicate_dates(self):
        for line, replacement in [(3, ",Hi PRIOR"), (9, "201912" + ",3" * 10), (4, "202002" + ",0" * 10)]:
            data, spec = archive()
            data[line] = replacement
            with self.assertRaises(ValueError):
                parse_archive(data, spec)

    def test_missing_codes_and_calendar_gaps_are_not_cash(self):
        data, spec = archive()
        data[4] = "202001,-99.99,-999" + ",3" * 8
        frame = parse_archive(data, spec)
        self.assertEqual(frame.isna().sum().sum(), 2)
        with self.assertRaisesRegex(ValueError, "Missing"):
            common_panel({"a": frame}, "2020-01", "2020-12")
        a = frame.fillna(0)
        with self.assertRaisesRegex(ValueError, "calendar"):
            common_panel({"a": a, "b": a.iloc[1:]}, "2020-01", "2020-12")
        a.index = pd.to_datetime(["2020-01-31", "2020-03-31"])
        with self.assertRaisesRegex(ValueError, "Non-contiguous"):
            common_panel({"a": a}, "2020-01", "2020-12")


class GrowthTests(unittest.TestCase):
    def test_compound_each_leg_before_subtracting_logs(self):
        days = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03"])
        f = sample(days)
        f["12_2_VW_D10"] = [.2, -.2, .1]
        m = monthly_panel(f)
        self.assertAlmostEqual(m["12_2_VW_D10"].iloc[0], -.04)
        self.assertAlmostEqual(m.market.iloc[0], .0201)
        g = paired_gaps(m, m)
        self.assertAlmostEqual(g["daily", "12_2", "VW", "market"].iloc[0], 12 * np.log(.96 / 1.0201))
        self.assertEqual(legs("1_0", "VW")[0], "1_0_VW_D1")
        self.assertEqual(legs("60_13", "ME5")[0], "60_13_ME5_Q1")
        self.assertEqual(legs("12_2", "EW")[0], "12_2_EW_D10")
        with self.assertRaisesRegex(ValueError, "identical months"):
            paired_gaps(m, m.iloc[1:])

    def test_drawdown_from_initial_cash_and_sharpe_from_rf(self):
        frame = pd.DataFrame({"r": [-.2, .5], "rf": [.01, .02]})
        x = metrics(frame).loc["r"]
        self.assertAlmostEqual(x.drawdown, -.2)
        self.assertAlmostEqual(x.cagr, 1.2 ** 6 - 1)
        excess = np.array([-.21, .48])
        self.assertAlmostEqual(x.sharpe, np.sqrt(12) * excess.mean() / excess.std(ddof=1))

    def test_relative_drag_and_year_omission(self):
        m = pd.DataFrame({"pick": 0., "market": 0.}, index=pd.date_range("2020-01-01", periods=24, freq="MS"))
        m.iloc[0, 0], m.iloc[12, 0] = .21, -.19
        stats = fragility(m, "pick", 500)
        self.assertAlmostEqual(stats["omit_year_min"], -.19)
        self.assertAlmostEqual(stats["omit_year_max"], .21)
        self.assertAlmostEqual((1 - stats["drag_bp"] / 1e4) ** 500 * 1.21 * .81, 1)

    def test_paired_bootstrap_family_and_reproducibility(self):
        m = sample(pd.date_range("2018-01-01", periods=54, freq="MS"))
        gaps = paired_gaps(m, m)
        x = paired_inference(gaps, length=6, repetitions=99)
        self.assertEqual(len(x), 48)
        self.assertEqual(set(x.months), {54, 30})
        np.testing.assert_allclose(x.holm, .48)
        pd.testing.assert_frame_equal(x, paired_inference(gaps, length=6, repetitions=99))


class ClockTests(unittest.TestCase):
    def setUp(self):
        d = pd.to_datetime(["2024-03-08", "2024-03-11", "2024-03-12"])
        self.frame = sample(d)
        self.release = pd.Series((d + pd.Timedelta(hours=17)).tz_localize("America/New_York"), index=d)
        self.ts = pd.DatetimeIndex(["2024-03-08 09:15", "2024-03-11 09:15", "2024-03-12 05:00",
                                    "2024-03-12 09:15", "2024-03-25 09:15"], tz="Asia/Shanghai")

    def test_dst_weekend_strict_clock_history_and_staleness(self):
        x = lagged_context(self.frame, self.ts, available_at=self.release, windows=(1, 2))
        self.assertTrue(x.iloc[[0, -1]].isna().all().all())
        self.assertEqual(x.released_at.iloc[1], self.release.iloc[0])
        self.assertEqual(x.released_at.iloc[2], self.release.iloc[0])  # release exactly at decision
        self.assertEqual(x.released_at.iloc[3], self.release.iloc[1])
        self.assertTrue(np.isnan(x["12_2_VW_2d"].iloc[2]))
        self.assertAlmostEqual(x["12_2_VW_2d"].iloc[3], 2 * np.log(1.02 / .99))

    def test_batched_release_and_future_invariance(self):
        release = self.release.copy()
        release.iloc[0] = release.iloc[1]
        x = lagged_context(self.frame, self.ts, available_at=release, windows=(1,))
        self.assertTrue(x.iloc[:3].isna().all().all())
        self.assertEqual(x.us_close.iloc[3].day, 11)
        self.frame.iloc[-1] = 10.
        pd.testing.assert_frame_equal(x, lagged_context(self.frame, self.ts, available_at=release, windows=(1,)))

    def test_reject_untrusted_timing(self):
        for invalid in [self.release.dt.tz_localize(None), self.release.iloc[1:],
                        self.release - pd.Timedelta(hours=2), self.release.iloc[::-1]]:
            with self.assertRaises(ValueError):
                lagged_context(self.frame, self.ts, available_at=invalid)
        with self.assertRaises(ValueError):
            lagged_context(self.frame, self.ts.tz_localize(None), available_at=self.release)


if __name__ == "__main__":
    unittest.main()
