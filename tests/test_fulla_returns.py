"""Synthetic regression checks against the SQL both full-A entry points execute."""
import math
import unittest

import duckdb

from quantlab import fullA_factors as v1, fullA_factors_v2 as v2


class FullAReturnTests(unittest.TestCase):
    def setUp(self):
        self.db = duckdb.connect(config={"threads": 1, "memory_limit": "160MB"})
        self.addCleanup(self.db.close)
        self.db.execute("""
            CREATE TABLE d0 AS
            SELECT code, i AS date, 10.0 AS open, 10.0 AS close, 10.0 AS preclose,
                   11.0 AS high, 9.0 AS low, 100 AS volume, 1000.0 AS amount,
                   2.0 AS turn, 1 AS tradestatus, 1.0::DOUBLE AS pctChg
            FROM range(0, 310) t(i) CROSS JOIN (VALUES ('control'), ('sample')) s(code)
            ORDER BY i DESC
        """)

    def row(self, i, fields, code="sample"):
        return self.db.execute(f"SELECT {fields} FROM fac WHERE code=? AND date=?", [code, i]).fetchone()

    def test_explicit_halt_only_and_both_paths_share_query(self):
        self.assertIs(v1.build_price_factors, v2.build_price_factors)
        self.db.execute("""
            UPDATE d0 SET pctChg=NULL, tradestatus=0, amount=0, volume=0
            WHERE code='sample' AND date BETWEEN 1 AND 8
        """)
        for i, change in enumerate(("tradestatus=1", "tradestatus=NULL", "volume=1", "volume=NULL",
                                    "amount=1", "amount=NULL", "pctChg='NaN'::DOUBLE"), start=2):
            self.db.execute(f"UPDATE d0 SET {change} WHERE code='sample' AND date=?", [i])
        v1.build_price_factors(self.db)
        self.assertEqual(self.row(1, "pctChg, ret_1"), (0., 0.))
        self.assertEqual(self.row(0, "fwd_1"), (0.,))
        for day in range(2, 9):
            self.assertEqual(self.row(day, "pctChg, ret_1"), (None, None))
        self.assertAlmostEqual(self.row(9, "ret_1")[0], .01)

    def test_unknown_change_breaks_only_intervals_that_include_it(self):
        self.db.execute("UPDATE d0 SET pctChg=NULL WHERE code='sample' AND date=30")
        v2.build_price_factors(self.db)
        for n in (1, 5, 20, 60, 120, 250):
            self.assertEqual(self.row(29 + n, f"ret_{n}"), (None,))
            self.assertAlmostEqual(self.row(30 + n, f"ret_{n}")[0], 1.01 ** n - 1)
            self.assertAlmostEqual(self.row(29 + n, f"ret_{n}", "control")[0], 1.01 ** n - 1)
        for n in (1, 5, 20):
            self.assertAlmostEqual(self.row(29 - n, f"fwd_{n}")[0], 1.01 ** n - 1)
            self.assertEqual(self.row(30 - n, f"fwd_{n}"), (None,))
            self.assertEqual(self.row(29, f"fwd_{n}"), (None,))
            self.assertAlmostEqual(self.row(30, f"fwd_{n}")[0], 1.01 ** n - 1)
        self.assertEqual(self.row(49, "vol_20, downside_vol_20, amihud_20"), (None, None, None))
        self.assertEqual(self.row(50, "vol_20, downside_vol_20"), (0., 0.))
        self.assertAlmostEqual(self.row(50, "amihud_20")[0], 10000.)
        self.assertEqual(self.row(89, "vol_60"), (None,))
        self.assertEqual(self.row(90, "vol_60"), (0.,))

    def test_invalid_values_and_genuine_losses(self):
        bad = [math.nan, math.inf, -math.inf, -100., -101.]
        changes = bad + [-20., -99.99999, 5.]
        self.db.executemany("UPDATE d0 SET pctChg=? WHERE code='sample' AND date=?",
                            [(value, i) for i, value in enumerate(changes, start=1)])
        v2.build_price_factors(self.db)
        for i in range(1, len(bad) + 1):
            self.assertEqual(self.row(i, "pctChg, ret_1"), (None, None))
            self.assertEqual(self.row(i - 1, "fwd_1"), (None,))
        for i, change in enumerate(changes[len(bad):], start=len(bad) + 1):
            self.assertAlmostEqual(self.row(i, "ret_1")[0], change / 100, places=11)
            self.assertAlmostEqual(self.row(i - 1, "fwd_1")[0], change / 100, places=11)

    def test_halts_inside_intervals_and_first_unknown_anchor(self):
        self.db.execute("UPDATE d0 SET pctChg=NULL WHERE code='sample' AND date=0")
        self.db.execute("UPDATE d0 SET pctChg=NULL, volume=0, amount=0, tradestatus=0 WHERE code='sample' AND date=3")
        self.db.execute("UPDATE d0 SET pctChg=-10 WHERE code='sample' AND date=5")
        v2.build_price_factors(self.db)
        expected = 1.01 ** 3 * .9 - 1
        self.assertEqual(self.row(0, "pctChg, ret_1"), (None, None))
        self.assertAlmostEqual(self.row(0, "fwd_5")[0], expected)
        self.assertAlmostEqual(self.row(5, "ret_5")[0], expected)
        self.assertEqual(self.row(1, "fwd_t1"), (0.,))
        self.assertAlmostEqual(self.row(3, "fwd_t1")[0], -.1)
        self.assertEqual(self.row(308, "fwd_t1, fwd_5, fwd_20"), (None, None, None))

    def test_missing_stock_day_is_not_a_shorter_horizon(self):
        self.db.execute("DELETE FROM d0 WHERE code='sample' AND date=30")
        v2.build_price_factors(self.db)
        self.assertEqual(self.row(29, "fwd_1, fwd_t1, fwd_5, fwd_20"), (None,) * 4)
        self.assertEqual(self.row(31, "ret_1, ret_5, ret_20"), (None,) * 3)
        self.assertAlmostEqual(self.row(32, "ret_1")[0], .01)
        self.assertEqual(self.row(49, "vol_20, ma20_gap"), (None, None))
        self.assertEqual(self.row(50, "vol_20, ma20_gap"), (0., 0.))
        self.assertAlmostEqual(self.row(51, "ret_20")[0], 1.01 ** 20 - 1)

    def test_t1_target_starts_at_next_close(self):
        self.db.execute("UPDATE d0 SET pctChg=NULL WHERE code='sample' AND date=15")
        self.db.execute("UPDATE d0 SET close=NULL WHERE code='sample' AND date=20")
        v2.build_price_factors(self.db)
        self.assertEqual(self.row(13, "fwd_t1"), (None,))
        self.assertEqual(self.row(14, "fwd_1, fwd_t1"), (None, .01))
        self.assertEqual(self.row(18, "fwd_t1"), (None,))
        self.assertEqual(self.row(19, "fwd_t1"), (None,))

    def test_direct_product_matches_every_trailing_and_forward_window(self):
        self.db.execute("""
            UPDATE d0 SET pctChg=CASE
                WHEN date IN (0, 17, 18, 39) THEN NULL
                WHEN date % 23=0 THEN -9.6
                ELSE ((date * 37) % 7 - 3) * 0.3 END
            WHERE code='sample'
        """)
        v2.build_price_factors(self.db)
        rows = self.db.execute("""
            SELECT pctChg, ret_1, ret_5, ret_20, ret_60, ret_120, ret_250, fwd_1, fwd_5, fwd_20
            FROM fac WHERE code='sample' ORDER BY date
        """).fetchall()
        changes = [r[0] for r in rows]
        for i, row in enumerate(rows):
            for offset, actual in zip((-1, -5, -20, -60, -120, -250, 1, 5, 20), row[1:]):
                start, end = sorted((i, i + offset))
                values = changes[start + 1:end + 1]
                if start < 0 or end >= len(rows) or None in values:
                    self.assertIsNone(actual)
                else:
                    self.assertAlmostEqual(actual, math.prod(1 + x / 100. for x in values) - 1., places=11)

    def test_duplicate_stock_day_fails_closed(self):
        self.db.execute("INSERT INTO d0 SELECT * FROM d0 WHERE code='sample' AND date=30")
        with self.assertRaisesRegex(duckdb.Error, "Duplicate full-A"):
            v2.build_price_factors(self.db)
