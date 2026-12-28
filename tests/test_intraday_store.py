from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quantlab.intraday import END, START
from quantlab.intraday.cohort import select
from quantlab.intraday.grid import CLOCK, batches, compact, decode, market_arrays
from quantlab.intraday.ingest import plan, read_state, run
from quantlab.intraday.sources import MINUTES, REVISION, Object, digest, fetch, inventory
from quantlab.intraday.store import available, bars5, load, market_day, totals

D = date(2025, 6, 6)


def session(symbol="SZ002130", day=D, ix=CLOCK):
    ii = np.arange(len(ix))
    ticks = np.asarray(ix, np.int16)
    return pa.table({
        "symbol": [symbol]*len(ii), "date": [day]*len(ii), "minute": ticks,
        "open": np.int32(1000+ii), "low": np.int32(999+ii), "high": np.int32(1001+ii),
        "close": np.int32(1000+ii), "shares": np.full(len(ii), 100, "int64"),
        "value_fen": np.int64(100*(1000+ii)), "flags": np.uint8(8*(ticks == 570)),
    })


class GridTest(unittest.TestCase):
    def test_clock_and_gaps(self):
        self.assertEqual(CLOCK[[0, 1, 120, 121, -1]].tolist(), [570, 571, 690, 781, 900])
        a = session(ix=CLOCK[CLOCK != 575])
        table = compact(a)
        self.assertEqual(decode(table["delta_fen"])[0, :3].tolist(), [1000, 0, 1009])
        self.assertEqual(table["observations"][0].as_py(), 240)
        self.assertEqual(table["traded_mask"][0].as_py() & 7, 5)
        b = bars5(a.to_pandas())
        self.assertEqual(b.end.iloc[24], 785)
        self.assertTrue(pd.isna(b.shares.iloc[0]))
        self.assertEqual(b.shares.iloc[1], 500)
        self.assertEqual(b.high_fen.iloc[1], 1010)

    def test_reject_bad_keys(self):
        for ix in ([570, 570], [700], [783, 782], [901]):
            with self.assertRaises(ValueError):
                compact(session(ix=ix))
        for bad in [pa.concat_tables([session("SZ002130"), session("SZ000001")]),
                    pa.concat_tables([session(day=END), session(day=START)])]:
            with self.assertRaises(ValueError):
                compact(bad)

    def test_vwap_flags(self):
        a = session()
        f = a.to_pandas()
        f.loc[1, "value_fen"] = np.nan
        f.loc[6, "flags"] = 4
        f.loc[11, ["flags", "shares", "value_fen"]] = [1, 0, np.nan]
        b = bars5(f)
        self.assertEqual(len(b), 48)
        self.assertTrue(b.vwap.iloc[:2].isna().all())
        self.assertAlmostEqual(b.vwap.iloc[2], 10.135)
        self.assertEqual(b.shares.sum(), 23900)
        t = pa.Table.from_pandas(f, schema=a.schema)
        self.assertEqual(compact(t)["missing_value"][0].as_py(), 1)
        self.assertEqual(compact(t)["reliable"][0].as_py(), 238)

    def test_market_past_does_not_use_rest_of_day(self):
        a = market_arrays()
        compact(pa.concat_tables([session(), session("SZ002131")]), a)
        b = market_arrays()
        compact(pa.concat_tables([session(ix=CLOCK[:50]), session("SZ002131", ix=CLOCK[:50])]), b)
        pd.testing.assert_frame_equal(market_day(a,D).iloc[:50], market_day(b,D).iloc[:50])
        self.assertTrue(np.all(market_day(a, D).active == 2))
        with self.assertRaises(ValueError):
            market_day(a, END+timedelta(days=1))

    def test_whole_sessions_at_row_group_and_calendar_boundary(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"a.parquet"
            t = pa.concat_tables([session(day=END), session(day=END+timedelta(days=1)), session("SZ002222")])
            pq.write_table(t, p, row_group_size=11)
            self.assertEqual([len(a) for a in batches(p, 29)], [241, 241])


class IngestTest(unittest.TestCase):
    def test_inventory_contract(self):
        with self.assertRaises(ValueError):
            inventory({"id": MINUTES, "sha": "wrong", "siblings": []})
        with self.assertRaises(ValueError):
            Object(MINUTES, REVISION, "../../a.parquet", 1, "f"*64)
        it = Object(MINUTES, REVISION, "data/1m/history/SZ/SZ002444-SZ002499.parquet", 1, "f"*64)
        self.assertEqual(plan([it], {"002130"}, ["SZ"], only=True), [])
        self.assertEqual(plan([it], {"002449"}, ["SZ"], only=True), [it])

    def test_corrupt_response_not_published(self):
        with TemporaryDirectory() as tmp, patch("quantlab.intraday.sources.requests.get") as net:
            p = Path(tmp)/"a.parquet"
            it = Object(MINUTES, REVISION, "a.parquet", 4, "f"*64)
            net.return_value.__enter__.return_value.iter_content.return_value = [b"PAR1"]
            with self.assertRaises(ValueError):
                fetch(it, p)
            self.assertFalse(p.exists())
            self.assertFalse(p.with_suffix(".part").exists())

    def test_resume_repair_and_integrity(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)/"cache"
            root = Path(tmp)/"derived"
            meta = dict(id=MINUTES, sha=REVISION, siblings=[])
            for name, data in [
                ("history/SZ/SZ002130-SZ002153", session()),
                ("repair/SZ/SZ-A", pa.concat_tables([session(), session(day=END)])),
            ]:
                p = cache/"data/1m"/(name+".parquet")
                p.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(data, p)
                meta["siblings"].append(dict(rfilename=p.relative_to(cache).as_posix(),
                    size=p.stat().st_size, lfs={"sha256": digest(p)}))
            args = (root, meta, ["SZ"], {"002130"})
            with patch("quantlab.intraday.sources.requests.get", side_effect=AssertionError):
                run(*args, cache=cache, limit=1, reserve=0)
                with self.assertRaises(ValueError):
                    available(read_state(root)[0])
                run(*args, cache=cache, reserve=0)
                run(*args, cache=cache, reserve=0)
            info, market = read_state(root)
            self.assertEqual(totals(info)["overlap_rows"], 241)
            self.assertEqual(totals(info)["rows"], 482)
            self.assertEqual(market["active"].sum(), 482)
            self.assertEqual(load(root, info, "days", "SZ002130").shape, (98, 4))
            self.assertEqual(len(load(root, info, "minutes", "SZ002130", D, D)), 241)
            with self.assertRaises(ValueError):
                load(root, info, "minutes", "SZ002132")
            with self.assertRaises(ValueError):
                run(*args, cache=cache, only=True)
            next((root/"days").glob("*.parquet")).write_bytes(b"broken")
            with self.assertRaises(ValueError):
                run(*args, cache=cache)

    def test_cohort_does_not_read_future(self):
        dates = pd.bdate_range("2022-01-01", "2023-12-31")
        f = pd.concat([pd.DataFrame(dict(stock_code=code, date=dates, amount=k*1e7, close=10+np.sin(np.arange(len(dates))*k),
                                factor=1, circ_mv=k*1000, is_st=0)) for k, code in enumerate(["002130", "000004", "600001"], 1)])
        names = select(f, 2023, k=1)
        f.loc[f.date >= "2023-01-01", "amount"] = 1e15
        self.assertEqual(names, select(f, 2023, k=1))
        self.assertNotIn("002130", names)
