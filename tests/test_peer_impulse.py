import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quantlab.timing.peer_impulse import (
    COLUMNS, K, LOOKBACK, _confirm, _market, _rosters, _z, build,
)


def sample():
    # Deliberately no daily OHLC, amount, industry, close or late-session fields.
    rng = np.random.default_rng(813)
    n, k = 250, 72
    r = rng.normal(0, .006, (n, k)) + rng.normal(0, .012, (n, 1))
    r[:, :28] += rng.normal(0, .02, (n, 1))
    p = 20 * np.exp(np.cumsum(r, axis=0))
    return SimpleNamespace(dates=pd.bdate_range("2022-01-03", periods=n),
                           symbols=pd.Index([f"SZ{i:06}" for i in range(k)]),
                           p1000=p, factor=np.ones_like(p))


class PeerImpulse(unittest.TestCase):
    def test_pairwise_corr_on_identical_dates_and_no_self(self):
        rng = np.random.default_rng(12)
        r = rng.normal(0, .01, (LOOKBACK, 80))
        r[:, :35] += rng.normal(0, .013, (LOOKBACK, 1))
        r[:45, 3] = np.nan
        r[-5:, 4] = np.nan
        r[::6, 5] = np.nan
        r[1::9, 0] = np.nan
        targets = np.array([0, 3, 4])
        market = _market(r, targets)
        np.testing.assert_allclose(market[:, 0], np.nanmean(r[:, 1:], axis=1))
        keep, peers = _rosters(r, market, targets)
        np.testing.assert_array_equal(keep, [0])
        resid = pd.DataFrame(r - market[:, :1])
        corr = resid.corr(min_periods=90)[0].drop([0, 3, 4])
        expected = corr[corr > 0].nlargest(K).index
        np.testing.assert_array_equal(peers[0], expected)
        self.assertNotIn(0, peers[0])

    def test_signal_range_warmup_and_prefix_invariance(self):
        m = sample()
        codes = ["000001", "000000"]
        full = build(m, codes)
        self.assertEqual(list(full), list(COLUMNS))
        self.assertEqual(full.index.names, ["code", "date"])
        self.assertTrue(full.loc[codes[0]].index.equals(m.dates))
        self.assertTrue(full.loc[codes[0]].iloc[:LOOKBACK].isna().all().all())
        self.assertGreater(full.peer_signal.count(), 150)
        self.assertTrue((full.abs().max() <= 1).all())
        np.testing.assert_allclose(full.peer_signal, full.iloc[:, :-1].mean(axis=1, skipna=False))
        cut = 213
        m.p1000[cut:, :10] *= 2.
        m.factor[cut:, 10:] = np.nan
        changed = build(m, codes)
        for code in codes:
            pd.testing.assert_frame_equal(full.loc[code].iloc[:cut], changed.loc[code].iloc[:cut],
                                          check_exact=True)
        self.assertTrue(changed.loc[codes[0]].iloc[cut:].isna().all().all())

    def test_same_month_target_jump_cannot_move_peer_only_terms(self):
        m = sample()
        original = build(m, ["000000", "000001"]).loc["000000"]
        alone = build(m, ["000000"]).loc["000000"]
        pd.testing.assert_frame_equal(original, alone)
        day = m.dates[205]
        month = m.dates.to_period("M") == day.to_period("M")
        m.p1000[month, 0] *= np.linspace(1., .65, month.sum())
        shock = build(m, ["000000"]).loc["000000"]
        peers = ["peer_impulse", "peer_breadth", "peer_drift", "peer_rotation"]
        self.assertTrue(shock.loc[month, peers].notna().all().all())
        np.testing.assert_allclose(original.loc[month, peers], shock.loc[month, peers], atol=1e-12)
        self.assertFalse(original.loc[month, "peer_signal"].equals(shock.loc[month, "peer_signal"]))

    def test_split_and_missing_prices(self):
        m = sample()
        base = build(m, ["000000"])
        m.p1000[179:, 0] /= 2
        m.factor[179:, 0] *= 2
        pd.testing.assert_frame_equal(base, build(m, ["000000"]), check_exact=True)
        m.p1000[180, 0] = 0.
        m.factor[190, 0] = np.nan
        m.p1000[200, 1:28] = np.nan
        missing = build(m, ["000000"])
        self.assertTrue(missing.iloc[[180, 181, 190, 191, 200, 201]].isna().all().all())
        self.assertEqual(missing.iloc[182].peer_impulse, base.iloc[182].peer_impulse)

    def test_signed_confirmation_and_lags(self):
        a = np.array([.9, -.8, -.3, .7, np.nan, .6])
        b = np.array([.5, -.9, .1, -.9, .3, np.nan])
        np.testing.assert_allclose(_confirm(a, b), [.5, -.8, 0., 0., np.nan, np.nan])
        r = np.ones((LOOKBACK + 2, 1))
        r[LOOKBACK - 1] = np.nan
        r[LOOKBACK] = 20.
        z = _z(r, np.ones(1), 5, 1)
        np.testing.assert_allclose(z[:, 0], np.tanh([2., 11.5]))
        r[LOOKBACK - 2] = np.nan
        self.assertTrue(np.isnan(_z(r, np.ones(1), 5, 1)).all())

    def test_reject_bad_targets_and_enforce_cutoff(self):
        m = sample()
        for codes in ([], ["000000", "000000"], ["999999"], ["SZ000000"]):
            with self.assertRaises(ValueError):
                build(m, codes)
        m.dates = pd.bdate_range("2028-01-03", periods=len(m.dates))
        with self.assertRaises(ValueError):
            build(m, ["000000"])
