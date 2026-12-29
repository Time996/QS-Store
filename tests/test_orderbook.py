from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
from contextlib import closing
import pandas as pd

from quantlab import orderbook as book


def sample():
    fields = ["51","名称","002130","10"] + [""]*5
    for side in (-1,1):
        for i in range(1,6):
            fields += [str(10+side*i/100), "30" if side<0 else "10"]
    return 'v_sz002130="'+"~".join(fields+["","20261225100000"])+'";'


class BookTests(TestCase):
    def test_levels(self):
        row = book.features(pd.DataFrame(book.parse(sample()))).iloc[0]
        self.assertEqual(row.bid5_price,9.95)
        self.assertEqual(row.ask5_price,10.05)
        self.assertAlmostEqual(row.obi5,.5)
        self.assertAlmostEqual(row.microprice,10.005)
        self.assertAlmostEqual(row.spread_bps,20)

    def test_session_and_missing(self):
        raw = book.parse(sample())[0]
        frame = book.features(pd.DataFrame([dict(raw,bid5_price=0),
             dict(raw,source_time=pd.Timestamp("2026-12-25 14:57:00"))]))
        self.assertTrue(pd.isna(frame.obi5.iloc[0]))
        self.assertFalse(frame.continuous.iloc[1])

    @patch.object(book.requests,"get")
    def test_duplicate(self,get):
        get.return_value.content = sample().encode("gbk")
        with TemporaryDirectory() as folder, patch.object(book,"ROOT",Path(folder)):
            for _ in range(2):
                book.collect(["sz002130"],1,1)
            with closing(sqlite3.connect(Path(folder)/"tencent.db")) as db:
                self.assertEqual(db.execute("select count(*) from quotes").fetchone()[0],1)

    @patch.object(book.requests, "get")
    def test_connection_closed_on_error_and_success(self, get):
        connect = sqlite3.connect
        handles = []

        def record(*args, **kwargs):
            handles.append(connect(*args, **kwargs))
            return handles[-1]

        with TemporaryDirectory() as folder, patch.object(book,"ROOT",Path(folder)), \
                patch.object(book.sqlite3, "connect", side_effect=record):
            get.return_value.content = sample().encode("gbk")
            book.collect(["sz002130"], 1, 1)
            with self.assertRaises(ValueError):
                book.collect(["sz000001"], 1, 1)
            self.assertEqual(len(handles), 2)
            for db in handles:
                with self.assertRaises(sqlite3.ProgrammingError):
                    db.execute("select 1")
