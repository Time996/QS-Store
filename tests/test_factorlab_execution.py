import unittest

import pandas as pd

from quantlab.factorlab.execution import _band, _limit_ok, _lot


class ExecutionRuleTests(unittest.TestCase):
    def test_board_and_st_bands(self):
        self.assertEqual(_band("sh.688001", pd.Timestamp("2026-01-05"), 0), 0.20)
        self.assertEqual(_band("sz.300001", pd.Timestamp("2020-08-24"), 0), 0.20)
        self.assertEqual(_band("sz.300001", pd.Timestamp("2020-08-21"), 0), 0.10)
        self.assertEqual(_band("sh.600000", pd.Timestamp("2026-01-05"), 1), 0.05)

    def test_whole_lot(self):
        self.assertEqual(_lot("sh.688001"), 200)
        self.assertEqual(_lot("sh.600000"), 100)
        self.assertEqual(_lot("sz.002130"), 100)

    def test_limit_and_suspension_checks(self):
        base = dict(date=pd.Timestamp("2026-01-05"), preclose=10.0, tradestatus=1.0, isST=0.0)
        self.assertTrue(_limit_ok("sh.600000", dict(base, open=10.5), "buy"))
        self.assertFalse(_limit_ok("sh.600000", dict(base, open=11.0), "buy"))
        self.assertTrue(_limit_ok("sh.600000", dict(base, open=9.5), "sell"))
        self.assertFalse(_limit_ok("sh.600000", dict(base, open=9.0), "sell"))
        self.assertFalse(_limit_ok("sh.600000", dict(base, open=10.5, tradestatus=0.0), "buy"))
        self.assertFalse(_limit_ok("sh.600000", dict(base, open=10.5, isST=1.0), "buy"))


if __name__ == "__main__":
    unittest.main()
