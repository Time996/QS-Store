import unittest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantlab.crossmarket.signals import (
    FACTORS, block, clocks, labels, limit_band, restrictions,
)
from quantlab.crossmarket.source import Market


def market(folder):
    dates = pd.bdate_range("2017-01-02", periods=450)
    symbols = pd.Index(["SH600001", "SH688001", "SZ002130", "SZ300001"])
    m = Market(folder, "w+", dates, symbols)
    rng = np.random.default_rng(94)
    m.factor[:] = 1.
    m.close[:] = 10. * np.exp(rng.normal(0., .008, m.shape).cumsum(axis=0))
    m.low[:], m.high[:] = .99 * m.close, 1.01 * m.close
    m.st[:] = 0
    m.cap[:], m.amount[:] = 1.e10, 1.e8
    for field in ("p935", "p945", "p1000", "p1010", "p1030", "p1430"):
        getattr(m, field)[:] = m.close
    m.usable[:], m.active[:], m.rv_bps[:], m.down_rv_bps[:] = 241, 230, 200, 100
    m.early_bps[:], m.late_bps[:] = 1600, 1200
    m.ep[:], m.bp[:] = .05, .4
    return m


class SignalTests(unittest.TestCase):
    def test_no_knowledge_of_today_close_or_execution(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            m = market(temp)
            cols = slice(0, 4)
            times = np.array([360])
            baseline = block(m, cols, times, m.close.copy())
            for key in ("close", "high", "low", "amount", "cap", "ep", "bp", "p1010",
                        "p1430", "late_bps", "rv_bps"):
                getattr(m, key)[360:] *= 2
            changed = block(m, cols, times, m.close.copy())
            self.assertEqual(len(baseline), 4)
            pd.testing.assert_frame_equal(baseline[list(FACTORS)], changed[list(FACTORS)])
            self.assertTrue(changed.blocked.all())
            self.assertFalse(baseline.blocked.any())

    def test_ex_rights_and_missing_fill(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            m = market(temp)
            m.factor[320:] = 2.
            for name in ("close", "p1000", "p1010"):
                getattr(m, name)[320:] *= .5
            m.p1010[320, 1] = np.nan
            m.p1010[340, 0] = np.nan
            out = labels(m, slice(0, 4), np.array([320, 449]), np.ones((2,4), bool))
            self.assertFalse(out["blocked"][0])
            self.assertTrue(out["blocked"][1])
            self.assertEqual(out["r20"][1], 0.)
            self.assertTrue(out["limited20"][0])
            self.assertAlmostEqual(out["r20"][0], m.close[339,0]/m.p1010[320,0]-1, places=6)
            self.assertTrue(np.isnan(out["r5"][4:]).all())

    def test_board_rules_and_asymmetric_limits(self):
        names = pd.Index(["SH600001", "SH688001", "SZ300001", "SZ000001"])
        days = pd.to_datetime(["2020-08-21", "2020-08-24"])
        status = np.array([[0,0,0,1], [0,0,0,1]])
        bands = limit_band(names, days, status)
        np.testing.assert_allclose(bands, [[.10,.20,.10,.05],[.10,.20,.20,.05]])
        buy, sell = restrictions(np.array([11.,8.,11.,10.]), np.full(4,10.), bands[1], status[1])
        np.testing.assert_array_equal(buy, [False,True,True,False])
        np.testing.assert_array_equal(sell, [True,False,True,True])

    def test_calendar_has_no_future_dependency(self):
        dates = pd.bdate_range("2012-01-02", periods=83)
        f = clocks(dates)
        g = clocks(dates[:51])
        pd.testing.assert_frame_equal(f[f.t < 50], g[g.t < 50])
        self.assertTrue(g.iloc[-1].t == 50)
        self.assertEqual(f.month.sum(), 4)


if __name__ == "__main__":
    unittest.main()
