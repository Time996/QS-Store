from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

import pandas as pd
from quantlab import high_frequency as hf


class FrequencyTests(TestCase):
    def test_missing_seconds_and_same_second(self):
        df = pd.DataFrame(dict(datetime=pd.to_datetime(["2026-12-25 09:30:03"]*2),
                               code="002130",price=[13,14],volume=[100,200]))
        grid = hf.seconds(df)
        self.assertEqual(grid.observed.sum(),1)
        self.assertTrue(pd.isna(grid.volume.iloc[2]))
        self.assertEqual(grid.volume.iloc[3],300)
        self.assertEqual(grid.close.iloc[3],14)
        self.assertFalse((grid.datetime.dt.hour==12).any())

    @patch.object(hf.time, "sleep")
    def test_pagination_rejects_short_page(self, sleep):
        with patch.object(hf,"fetch",side_effect=["61",[{}]*60,[]]):
            with self.assertRaises(ValueError):
                hf.bills("sz002130","2026-12-25")

    def test_incremental_and_coverage(self):
        rows = [dict(day=str(t),open=1,high=2,low=1,close=2,volume=1,amount=2)
                for hour in ["09:35","13:05"] for t in
                pd.date_range("2026-12-25 "+hour,periods=24,freq="5min")]
        with TemporaryDirectory() as d, patch.object(hf,"ROOT",Path(d)), patch.object(
                hf,"fetch",side_effect=[rows[:-1], rows[-2:]]):
            symbol = "sz002130"
            report = Path(d)/"coverage/sz002130.json"
            hf.update(symbol)
            hf.audit(symbol)
            self.assertEqual(json.loads(report.read_text())[0]["missing"],["15:00"])
            self.assertEqual(len(hf.update(symbol)),48)
            hf.audit(symbol)
            self.assertTrue(json.loads(report.read_text())[0]["complete"])

    def test_volume_share(self):
        from quantlab.discovery import five_minute_features
        times = [t for hour in ["09:35","13:05"] for t in
                 pd.date_range("2026-12-25 "+hour,periods=24,freq="5min")]
        bars = pd.DataFrame(dict(datetime=times,code="002130",close=10,volume=100))
        signals = five_minute_features(bars,[times[0].normalize()],["002130"])
        self.assertEqual(signals["尾盘量占比"].iloc[0,0],.125)
