from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quantlab.alpha101 import _alpha_panel_one


class Alpha101Tests(unittest.TestCase):
    def test_wq101_intraday_strength_formula(self) -> None:
        idx = pd.date_range("2025-01-01", periods=10, freq="B")
        cols = ["A", "B"]
        o = pd.DataFrame([[10.0, 20.0]] * 10, index=idx, columns=cols)
        h = pd.DataFrame([[11.0, 22.0]] * 10, index=idx, columns=cols)
        l = pd.DataFrame([[9.0, 19.0]] * 10, index=idx, columns=cols)
        c = pd.DataFrame([[10.5, 21.0]] * 10, index=idx, columns=cols)
        panel = {
            "open": o, "high": h, "low": l, "close": c,
            "volume": pd.DataFrame([[1000.0, 2000.0]] * 10, index=idx, columns=cols),
            "vwap": (h + l + c) / 3.0,
            "adv20": pd.DataFrame([[900.0, 1800.0]] * 10, index=idx, columns=cols),
            "returns": c.pct_change().fillna(0.0),
        }
        out = _alpha_panel_one(panel)
        expected = (c - o) / ((h - l) + 0.001)
        pd.testing.assert_frame_equal(out["WQ101"], expected)


if __name__ == "__main__":
    unittest.main()
