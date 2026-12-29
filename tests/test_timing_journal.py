import unittest

import numpy as np
import pandas as pd

from quantlab.timing.journal import additions, intraday_history, observations, price_path


class JournalTests(unittest.TestCase):
    @staticmethod
    def market():
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2013-01-01", periods=650)
        p = pd.Series(np.exp(rng.normal(.001, .02, len(dates)).cumsum()) * 12, index=dates)
        a = p * np.exp(rng.normal(0, .01, len(p)))
        d = pd.DataFrame(dict(close=p, open=a, factor=1., px600=(p+a)/2))
        return d, p * np.exp(rng.normal(0, .003, len(p)))

    def test_id_skips_last_month_and_counts_flat_days(self):
        p = pd.Series(np.r_[100., 101., 104., np.repeat(103., 229), np.repeat(51.5, 21)])
        self.assertEqual(len(p), 253)
        out = price_path(p).iloc[-1]
        self.assertAlmostEqual(out.pret, .03)
        self.assertAlmostEqual(out.id, -1/231)
        self.assertAlmostEqual(out.max21, 0.)
        self.assertAlmostEqual(out.high52, 51.5/104)
        self.assertAlmostEqual(out.continuous_momentum, .03/231)
        self.assertAlmostEqual(price_path(1/p).iloc[-1].id, -1/231)

    def test_complete_formation_and_maximum(self):
        d, _ = self.market()
        p = d.close.copy()
        p.iloc[-100] = np.nan
        row = price_path(p).iloc[-1]
        self.assertTrue(np.isnan(row.id) and np.isnan(row.pret) and np.isnan(row.high52))
        self.assertAlmostEqual(row.max21, p.pct_change(fill_method=None).iloc[-21:].max())

    def test_dividend_adjustment_and_half_hour(self):
        d, end = self.market()
        orig = intraday_history(d, end)
        d.loc[d.index[450]:, ["close", "open", "px600"]] /= 2
        d.loc[d.index[450]:, "factor"] = 2.
        end.iloc[450:] /= 2
        block = intraday_history(d, end)
        pd.testing.assert_frame_equal(orig, block)
        expected = np.log(d.close * d.factor).diff()
        np.testing.assert_allclose(block.overnight_1 + block.day_1, expected, atol=1e-12)
        self.assertAlmostEqual(block.same_slot_21.iloc[-1], np.log(end/d.px600).iloc[-21:].sum())

    def test_future_changes_cannot_affect_clock(self):
        d, end = self.market()
        baseline = observations(d, end)
        d.iloc[520:] *= 4
        end.iloc[520:] *= 11
        changed = observations(d, end)
        for x, y in zip(baseline, changed, strict=True):
            pd.testing.assert_frame_equal(x.iloc[:521], y.iloc[:521])
            self.assertFalse(x.iloc[521:].equals(y.iloc[521:]))
        with self.assertRaises(ValueError):
            observations(d, end.shift(freq="D"))
        with self.assertRaises(ValueError):
            observations(d.iloc[::-1], end.iloc[::-1])

    def test_widths_and_neutral_controls(self):
        d, end = self.market()
        x = additions(*observations(d, end))
        self.assertEqual({v.shape for v in x.values()}, {(650, 17)})
        self.assertTrue(np.isfinite(x["both"]).all())
        self.assertFalse(x["zero"].any())
        np.testing.assert_array_equal(x["path"] + x["clock"], x["both"])
        self.assertFalse(x["path"][:, 5:].any() or x["clock"][:, :5].any())
        self.assertFalse(x["path"][:60].any())


if __name__ == "__main__":
    unittest.main()
