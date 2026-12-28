from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quantlab.intraday.depth import DEPTH, DEPTH_REV, files, summarize
from quantlab.intraday.depth_audit import reconcile


def snapshot(ms=34200000, ticker="002130", **changes):
    row = dict(ticker=ticker, time_ms=ms, cumulative_volume=1000, trade_count=4, last_price_x10000=100000)
    for i in range(1, 11):
        row[f"ask_price_{i}_x10000"] = 100000+i*100
        row[f"bid_price_{i}_x10000"] = 100000-i*100
        row[f"ask_volume_{i}"] = 100
        row[f"bid_volume_{i}"] = 300
    return {**row, **changes}


class DepthTests(unittest.TestCase):
    def check(self, rows):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        p = root/"sample.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        stats = summarize(p, root, ["002130"])
        return root, stats, pd.read_parquet(root/"bins.parquet")

    def test_ladder_and_invalid_outer_level(self):
        _, stats, b = self.check([snapshot(), snapshot(34203000, ask_volume_10=0),
                                  snapshot(34206000, ask_price_1_x10000=99900),
                                  snapshot(34210000, bid_price_4_x10000=99900)])
        minute = b[b.span==1].iloc[0]
        self.assertEqual((minute.n1,minute.n3,minute.n5,minute.n10), (3,3,2,1))
        self.assertEqual(stats["ten_valid"], 1)
        self.assertAlmostEqual(minute.obi10, .5)
        self.assertAlmostEqual(minute.spread_bps, 20)
        self.assertAlmostEqual(minute.micro_bps, 5)
        self.assertAlmostEqual(minute.best_share, .1, places=6)

    def test_time_edges_and_distinct_levels(self):
        _, stats, b = self.check([snapshot(s*1000) for s in (33900,34200,34260,41399,41400,46800,53819,53820,54000)]
                                 + [snapshot(34200000, "600000")])
        self.assertEqual(stats["sessions"], 2)
        self.assertEqual(stats["regular"], 6)
        self.assertEqual(stats["observations"], 10)
        self.assertEqual(stats["detail"], 9)
        self.assertEqual(b[b.span.eq(1)].bar_end.tolist(), [571,572,690,781,897])
        self.assertEqual(b[b.span.eq(30) & b.ticker.eq("600000")].observed.sum(), 1)
        self.assertFalse(b[b.span.eq(1)].ticker.eq("600000").any())
        self.assertEqual(b[b.span.eq(0)].observed.sum(), 10)

    def test_invalid_books_are_missing_not_neutral(self):
        _, stats, b = self.check([snapshot(bid_price_1_x10000=0), snapshot(bid_volume_1=0)])
        self.assertEqual(stats["repeated_clocks"], 1)
        self.assertFalse(b.obi1.notna().any())
        self.assertFalse(b.spread_bps.notna().any())
        self.assertEqual(b.n1.sum(), 0)

    def test_later_data_cannot_change_completed_bin(self):
        _, _, b = self.check([snapshot(), snapshot(34260000, bid_volume_1=8000)])
        _, _, a = self.check([snapshot()])
        pd.testing.assert_frame_equal(b[(b.span==1) & (b.bar_end==571)], a[a.span==1])

    def test_audit_flags_short_final_snapshot(self):
        root, _, _ = self.check([snapshot(), snapshot(54000000, trade_count=6)])
        (root/"bins").mkdir()
        (root/"bins.parquet").replace(root/"bins/2026-04-01_00.parquet")
        pd.DataFrame([dict(trade_date="2026-04-01", ticker="002130", row_count=7)]).to_parquet(root/"calendar.parquet")
        pd.DataFrame([dict(date=pd.Timestamp("2026-04-01"), stock_code="002130",
                           volume=1050, close=10)]).to_parquet(root/"daily.parquet")
        row = reconcile(root, {"parts":["2026-04-01_00"]},root/"calendar.parquet",root/"daily.parquet").iloc[0]
        self.assertFalse(row.joint)
        self.assertTrue(row.close_match)
        self.assertFalse(row.volume_match)
        self.assertTrue(row.less_than_calendar)
        self.assertTrue(row.stops_at_1500)

    def test_only_target_dataset_and_dates(self):
        meta = dict(id=DEPTH, sha=DEPTH_REV, siblings=[
            dict(rfilename=f"data/l2_snapshots/trade_date={day}/code_prefix=00/part-00000.parquet",
                 size=400, lfs={"sha256":"a"*64}) for day in ["2026-07-24", "2026-12-11"]])
        self.assertEqual(len(files(meta, ["00"])), 1)
        with self.assertRaises(ValueError):
            files(meta, ["68"])
