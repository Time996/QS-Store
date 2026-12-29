from datetime import date
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

from quantlab.intraday.windows import executions, morning, CELLS
from quantlab.crossmarket.windows import axis, conservative, mismatch, restore


def table():
    minutes = np.arange(570,631,dtype="int16")
    n = len(minutes)
    px = np.arange(1000,1000+n,dtype="int32")
    return pa.table(dict(date=[date(2025,2,10)]*n, symbol=["SZ002130"]*n,
                         minute=minutes, open=px, high=px+1, low=px-1, close=px+1,
                         shares=np.full(n,1200), flags=np.zeros(n,dtype="uint8")))


class ClockTests(unittest.TestCase):
    def test_no_retroactive_signals(self):
        t = table()
        early = t.filter(pa.array(t["minute"].to_numpy() < 600))
        self.assertEqual(morning(t).to_pylist(), morning(early).to_pylist())
        self.assertEqual(morning(t)["seen"][0].as_py(), 29)
        self.assertEqual(morning(t)["early_qty"][0].as_py(), 29*1200)
        self.assertEqual(morning(t)["last_qty"][0].as_py(), 5*1200)

    def test_gap_and_integer_price_restoration(self):
        t = table()
        clipped = t.filter(pa.array(t["minute"].to_numpy() != 608))
        p, q, safe = restore(executions(clipped))
        self.assertEqual(tuple(p[0,:4]), (1037,1038,0,1040))
        self.assertEqual(p[0,CELLS.index(610)], 1041)
        self.assertEqual(p[0,-1],1061)
        self.assertEqual(q[0,2],0)
        np.testing.assert_array_equal(safe, q)
        self.assertIs(type(axis(type("Market",(),{"dates":[1,2],"symbols":["x"]}), np.int64(1))[0]),int)

    def test_flags_and_negative_volume(self):
        q = np.array([80,100,254,750,200,240,320])
        f = np.array([4,4,4,1,32,6,2])
        np.testing.assert_array_equal(conservative(q,f),[0,0,154,0,0,140,320])
        with self.assertRaises(ValueError):
            conservative(np.array([-1]),np.array([0]))

    def test_original_demand_is_weighted_by_money(self):
        x = pd.DataFrame(dict(value=[2000.,-4000.],filled=[100,-100],q=[2000,500]))
        result = list(mismatch("sample",2021,"reported",x))[1]
        self.assertEqual(result["over"], 1)
        self.assertAlmostEqual(result["unmet"], .5)
