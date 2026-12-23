from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quantlab.alpha158 import ALPHA158_DEFS, _alpha158_panel_one


class Alpha158Tests(unittest.TestCase):
    def test_definition_shape(self) -> None:
        names = [d["name"] for d in ALPHA158_DEFS]
        self.assertEqual(len(names), 158)
        self.assertEqual(len(set(names)), 158)
        self.assertEqual(len(ALPHA158_DEFS[:13]), 13)
        self.assertEqual(sum(1 for d in ALPHA158_DEFS if d["name"] in ("KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2")), 9)
        self.assertEqual(sum(1 for d in ALPHA158_DEFS if d["subfamily"] == "trend"), 25)

    def test_base_and_rolling_identities(self) -> None:
        idx = pd.date_range("2024-01-01", periods=75, freq="B")
        cols = ["A", "B"]
        base = np.arange(1, 76, dtype=float)[:, None] + np.array([100.0, 200.0])[None, :]
        o = pd.DataFrame(base * 0.99, index=idx, columns=cols)
        h = pd.DataFrame(base * 1.02, index=idx, columns=cols)
        l = pd.DataFrame(base * 0.98, index=idx, columns=cols)
        c = pd.DataFrame(base, index=idx, columns=cols)
        v = pd.DataFrame(1_000_000.0 + np.arange(75)[:, None] * 1000.0 + np.array([0.0, 5000.0])[None, :], index=idx, columns=cols)
        panel = {"open": o, "high": h, "low": l, "close": c, "volume": v, "vwap": (h + l + c) / 3.0}
        out = _alpha158_panel_one(panel)
        self.assertEqual(len(out), 158)
        pd.testing.assert_frame_equal(out["KMID"], (c - o) / o)
        pd.testing.assert_frame_equal(out["KLEN"], (h - l) / o)
        pd.testing.assert_frame_equal(out["ROC10"].iloc[10:], (c.shift(10) / c).iloc[10:])
        self.assertTrue((out["CNTP5"].iloc[10:] > 0.999).all().all())
        self.assertTrue((out["MAX5"].iloc[10:] > 1.0).all().all())
        self.assertTrue(out["BETA20"].notna().iloc[30:].all().all())
        self.assertTrue(out["RSQR20"].notna().iloc[30:].all().all())
        self.assertTrue(out["RANK20"].notna().iloc[30:].all().all())


if __name__ == "__main__":
    unittest.main()
