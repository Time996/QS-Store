from __future__ import annotations

import sqlite3
import unittest
from datetime import datetime

from quantlab.fullmarket_report import symbol_text
from quantlab.realtime import (
    CN_TZ,
    RealtimeEngine,
    _add_live_strength,
    _market_status,
    _quote_live_record,
    _rank_pct,
)
from quantlab.sync import _apply_cached_amounts
from quantlab.providers.tencent import TencentClient


class MarketStatusTests(unittest.TestCase):
    def test_trading_session_detection(self) -> None:
        day = datetime(2026, 12, 21, 10, 0, tzinfo=CN_TZ)
        quote = datetime(2026, 12, 21, 10, 0, 1, tzinfo=CN_TZ)
        trading = _market_status(day, quote)
        self.assertTrue(trading["is_trading"])
        self.assertEqual(trading["label"], "交易中")
        lunch = _market_status(day.replace(hour=12), quote.replace(hour=12))
        self.assertFalse(lunch["is_trading"])
        self.assertEqual(lunch["label"], "午间休市")
        closed = _market_status(day.replace(hour=16), quote.replace(hour=15, minute=1))
        self.assertFalse(closed["is_trading"])
        self.assertEqual(closed["label"], "已收盘")
        weekend = _market_status(datetime(2026, 12, 19, 10, 0, tzinfo=CN_TZ), quote)
        self.assertEqual(weekend["label"], "周末休市")
        # Weekday holiday: quote date is older than today, so not treated as live trading.
        holiday = _market_status(day, datetime(2026, 12, 18, 15, 0, tzinfo=CN_TZ))
        self.assertFalse(holiday["is_trading"])
        self.assertIn("休市", holiday["label"])


class LiveOverlayTests(unittest.TestCase):
    def test_quote_overlay_amount_ratio_and_missing_values(self) -> None:
        static = {
            "symbol": "000001", "asset_type": "stock", "avg_amount_20d": 1_000_000_000.0,
            "static_composite": 66.0, "rating": "B",
        }
        quotes = {
            "000001": {
                "price": 10.5, "prev_close": 10.0, "pct_chg": 5.0,
                "amount_cny": 1_500_000_000.0, "turnover_rate": 2.5,
                "quote_time": "20261221103015", "open": 10.0, "high": 10.6,
                "low": 9.9, "volume_ratio": 1.8,
            }
        }
        rec = _quote_live_record(static, quotes)
        self.assertTrue(rec["quote_valid"])
        self.assertAlmostEqual(rec["amount_ratio"], 1.5)
        self.assertEqual(rec["quote_time"], "2026-12-21 10:30:15")
        self.assertEqual(rec["static_composite"], 66.0)
        missing = _quote_live_record(static, {})
        self.assertFalse(missing["quote_valid"])
        self.assertIsNone(missing["price"])
        self.assertIsNone(missing["amount_ratio"])

    def test_live_strength_within_asset_type(self) -> None:
        rows = [
            {"symbol": "A", "asset_type": "stock", "pct_chg": 8.0, "amount_ratio": 2.0, "live_strength": None},
            {"symbol": "B", "asset_type": "stock", "pct_chg": 2.0, "amount_ratio": 1.0, "live_strength": None},
            {"symbol": "C", "asset_type": "stock", "pct_chg": -1.0, "amount_ratio": 0.5, "live_strength": None},
            {"symbol": "D", "asset_type": "etf", "pct_chg": 1.0, "amount_ratio": 1.0, "live_strength": None},
        ]
        _add_live_strength(rows)
        self.assertAlmostEqual(rows[0]["live_strength"], 100.0, places=1)
        self.assertAlmostEqual(rows[2]["live_strength"], 0.0, places=1)
        self.assertAlmostEqual(rows[3]["live_strength"], 50.0, places=1)
        self.assertAlmostEqual(rows[1]["live_strength"], 50.0, places=1)
        self.assertEqual(_rank_pct({"A": None, "B": 1.0, "C": 1.0}), {"A": None, "B": 50.0, "C": 50.0})

    def test_first_cycle_alerts_and_delta_alerts(self) -> None:
        engine = RealtimeEngine.__new__(RealtimeEngine)
        engine._prev_quotes = None
        cand = [
            {"symbol": "000001", "name": "测试", "asset_type": "stock", "pct_chg": 6.0, "amount_ratio": 1.6, "price": 10.6, "quote_time": "2026-12-21 10:00:00"},
        ]
        alerts = engine._build_alerts(cand, [], True)
        kinds = {a["kind"] for a in alerts}
        self.assertIn("state_up", kinds)
        self.assertIn("volume", kinds)
        engine._prev_quotes = {"000001": {"pct_chg": 4.5, "amount_ratio": 1.2, "price": 10.4}}
        delta = engine._build_alerts(cand, [], True)
        self.assertEqual({a["kind"] for a in delta}, {"up", "volume"})
        self.assertIn("+1.50", next(a["detail"] for a in delta if a["kind"] == "up"))


class ArtifactRegressionTests(unittest.TestCase):
    def test_tencent_amount_multiplier_for_star_board(self) -> None:
        self.assertEqual(TencentClient.amount_multiplier("688981"), 1.0)
        self.assertEqual(TencentClient.amount_multiplier("689009"), 1.0)
        self.assertEqual(TencentClient.amount_multiplier("600519"), 100.0)
        self.assertEqual(TencentClient.amount_multiplier("300750"), 100.0)

    def test_symbol_text_preserves_leading_zeros(self) -> None:
        self.assertEqual(symbol_text("000729"), "000729")
        self.assertEqual(symbol_text(729), "000729")
        self.assertEqual(symbol_text(729.0), "000729")
        self.assertEqual(symbol_text("000001.SZ"), "000001")
        self.assertEqual(symbol_text(None), "")

    def test_fallback_preserves_cached_turnover(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE prices_daily (symbol TEXT, date TEXT, amount REAL)")
        conn.execute("INSERT INTO prices_daily VALUES ('000001','2026-12-21',123456.0)")
        bars = [
            {"date": "2026-12-21", "amount": 999.0},
            {"date": "2026-12-18", "amount": 888.0},
        ]
        _apply_cached_amounts(conn, "000001", bars, "2019-01-01", "2026-12-21")
        self.assertEqual(bars[0]["amount"], 123456.0)
        self.assertEqual(bars[1]["amount"], 888.0)
        conn.close()


if __name__ == "__main__":
    unittest.main()
