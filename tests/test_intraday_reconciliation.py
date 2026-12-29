from datetime import date
import unittest

import duckdb
import numpy as np
import pandas as pd

from quantlab.intraday.audit import reconcile, check_counts
from quantlab.intraday.prints import minutes, rebuild, timing
from quantlab.timing.print_replay import substitute_grid
from quantlab.timing.dual_clock import AM
from tests.test_timing_dual import setup


def trades():
    t = [33900,34200,35999,36000,36300,36359,36360,41400,46800,54000]
    return pd.DataFrame(dict(ticker="002130",tran_id=np.arange(len(t)),time_s=t,side="B",
                             price_x10000=np.arange(1000,1000+len(t))*100,volume=np.arange(1,len(t)+1)*100))


class StrictTradeClock(unittest.TestCase):
    def test_no_lunch_or_boundary_leakage(self):
        f = trades()
        np.testing.assert_array_equal(minutes(f.time_s),[570,571,600,601,606,606,607,690,781,900])
        b = rebuild(f,date(2025,1,2)).set_index("minute")
        self.assertEqual(b.loc[600,"close"],1002)
        self.assertEqual(b.loc[606,"open"],1004)
        self.assertEqual(b.loc[606,"close"],1005)
        self.assertAlmostEqual(b.loc[606,"vwap"],(10.04*5+10.05*6)/11)
        self.assertEqual(b.shares.sum(),f.volume.sum())
        self.assertEqual(b.loc[599,"shares"],0)
        self.assertTrue(np.isnan(b.loc[599,"vwap"]))
        with self.assertRaises(ValueError):
            minutes([43000])

    def test_exclude_bad_trades(self):
        for f in [trades().assign(ticker="600001"),trades().assign(tran_id=4),trades().assign(volume=0),
                  trades().iloc[::-1],trades().assign(price_x10000=100001)]:
            with self.assertRaises(ValueError):
                rebuild(f,date(2025,1,2))
        with self.assertRaises(ValueError):
            rebuild(trades(),date(2026,12,21))

    def test_volume_brackets_are_not_fills(self):
        f = trades()
        b = rebuild(f,date(2025,1,2))
        result = timing(b,f,b)
        self.assertTrue(result.bracketed.all())
        copy = b.copy()
        copy.loc[copy.minute==600,"shares"]+=500
        self.assertTrue(timing(copy,f,b).loc[lambda x:x.minute.eq(600),"later_volume"].iloc[0])
        self.assertTrue(result.equal_volume.all())

    def test_execution_only_switch_cannot_change_the_signal(self):
        d,g = setup()
        f = trades()
        b = rebuild(f,d.index[-1].date())
        b.date = pd.to_datetime(b.date)
        first = substitute_grid(g,b,False)
        strict = substitute_grid(g,b,True)
        self.assertEqual(first.price[-1,AM],g.price[-1,AM])
        self.assertEqual(strict.price[-1,AM],10.02)
        self.assertEqual(first.quantity[-1,AM+6],1100)
        self.assertEqual(g.quantity[-1,AM+6],1_000_000)
        np.testing.assert_allclose(first.price[-1,AM+6:],strict.price[-1,AM+6:],equal_nan=True)
        np.testing.assert_array_equal(first.price[:-1],g.price[:-1])


class AuditCounts(unittest.TestCase):
    def test_full_join_retains_missing_and_unreliable_rows(self):
        day = date(2025,2,5)
        bars = pd.DataFrame(dict(symbol=["SZ002130","SH600001"],date=day,observations=241,usable=240,
                                 active=239,reliable=[239,238],missing_value=[0,1],flags=[0,2],
                                 close_fen=1000,daily_shares=40000,known_yuan=400000))
        daily = pd.DataFrame(dict(stock_code=["002130","000002"],date=day,close=10.,volume=40001,amount=400002))
        with duckdb.connect() as db:
            db.register("bars",bars)
            db.register("daily",daily)
            rows = reconcile(db,day,day)
        market = dict(quotes=np.array([480]),active=np.array([478]),clean_n=np.array([477]))
        total = dict(sessions=2,rows=482)
        result = check_counts(rows,market,total)
        self.assertEqual((result["all_keys"],result["joined"],result["minute_only"]),(3,1,1))
        self.assertEqual(result["both_match"],1)
        self.assertEqual(result["amount_match"],1)
        with self.assertRaises(ValueError):
            check_counts(rows.assign(distinct_keys=0),market,total)
        with self.assertRaises(ValueError):
            check_counts(rows,market,dict(sessions=2,rows=100))
