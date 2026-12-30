from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.constituents import (
    OLD, NEW, alias, chunks, clean, fetch, identity, schedule, weights_by_date,
)


class ConstituentTests(unittest.TestCase):
    def test_dates_have_no_lookahead(self):
        d=pd.DatetimeIndex(["2019-11-29","2019-12-31","2020-01-02","2020-01-23","2020-02-03","2020-02-28"])
        m=SimpleNamespace(dates=d,symbols=pd.Index(["SZ000001","SZ000002"]))
        with patch("quantlab.crossmarket.constituents.calendar",return_value=d[2:]), \
                patch("quantlab.crossmarket.constituents.SIZE",{"000905":1}):
            x=schedule(m)
            np.testing.assert_array_equal(x.close,d[[1,3]])
            np.testing.assert_array_equal(x.stale,d[[0,1]])
            t=pd.DataFrame(dict(code="000905",date=d[[0,1,3,5]],
                                price_key=["SZ000002","SZ000001","SZ000002","SZ000001"],weight=1.))
            a=weights_by_date(m,t)
            b=weights_by_date(m,t,lag=True)
            self.assertEqual(a["000905",2][0].item(),0)
            self.assertEqual(b["000905",2][0].item(),1)
            self.assertEqual(a["000905",4][0].item(),1)
            with self.assertRaises(ValueError):
                weights_by_date(m,t.drop(1))

    def test_alias_requires_exact_agreement_before_change(self):
        day=pd.Timestamp("2024-12-31")
        f=pd.DataFrame(dict(symbol=[OLD,NEW],weight=[.3,.3]))
        self.assertEqual(alias(day,f).symbol.tolist(),[OLD])
        for bad in [f.tail(1),f.assign(weight=[.3,.4])]:
            with self.assertRaises(ValueError):
                alias(day,bad)
        with self.assertRaises(ValueError):
            alias(pd.Timestamp("2025-02-28"),f)
        self.assertEqual(alias(pd.Timestamp("2025-02-28"),f.tail(1)).symbol.item(),NEW)

    def test_rounding_duplicate_and_issuer_count(self):
        day=pd.Timestamp("2022-07-29")
        raw=pd.DataFrame(dict(stock_code=[f"{i:06d}.SZ" for i in range(1,501)],weight=.2))
        self.assertEqual(identity(raw),identity(raw.iloc[::-1]))
        frame,meta=clean("000905",day,raw)
        self.assertAlmostEqual(frame.weight.sum(),1.)
        self.assertEqual(meta["members"],500)
        for bad in (raw.head(499),pd.concat([raw,raw.tail(1)]),raw.assign(weight=.21),
                    raw.assign(stock_code="123456.WR")):
            with self.assertRaises(ValueError):
                clean("000905",day,bad)

    def test_offline_never_downloads_or_truncates(self):
        self.assertEqual(len(chunks("000852",pd.Timestamp("2023-01-31"))),2)
        self.assertEqual(len(chunks("000905",pd.Timestamp("2023-01-31"))),1)
        with TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                fetch(Path(d),"000905",pd.Timestamp("2023-01-31"),True)
