import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.pipeline.composite_enhance_v4 import (
    FAMILIES,
    MAX_INDUSTRY_WEIGHT,
    MAX_STOCK_WEIGHT,
    _bh,
    _block_bootstrap_p,
    _score_and_select,
    _select_factors,
    _turnover_cost,
)


def _states(dates):
    return pd.DataFrame({"date": dates, "state": ["risk_on"] * len(dates)})


class SelectionTests(unittest.TestCase):
    def _ic(self, dates):
        rows = []
        for i, d in enumerate(dates):
            for f, val in [("bp", 0.05), ("vol_20", -0.06), ("amount_20", -0.04),
                           ("ret_20", 0.03), ("roe_ttm", 0.02)]:
                rows.append({"date": d, "factor": f, "ic": val + 0.001 * (i % 3)})
        return pd.DataFrame(rows)

    def test_family_balanced_selection_and_no_lookahead(self):
        dates = pd.bdate_range("2021-01-29", periods=26, freq="ME").strftime("%Y-%m-%d").tolist()
        ic = self._ic(dates)
        train = dates[:24]
        states = _states(dates)
        sel, meta = _select_factors(ic, train, "risk_on", states, pd.DataFrame())
        self.assertEqual(meta["method"], "family_best_equal")
        self.assertEqual(set(x["family"] for x in sel), set(FAMILIES))
        got = {x["factor"]: x["sign"] for x in sel}
        self.assertEqual(got["bp"], 1)
        self.assertEqual(got["vol_20"], -1)
        self.assertAlmostEqual(sum(x["weight"] for x in sel), 1.0, places=12)
        # add an opposite future observation outside the training window: ignored
        future = pd.DataFrame([{"date": dates[24], "factor": "bp", "ic": -0.5}])
        sel2, _ = _select_factors(pd.concat([ic, future], ignore_index=True), train, "risk_on", states, pd.DataFrame())
        self.assertEqual({x["factor"]: x["sign"] for x in sel2}, got)


class PortfolioTests(unittest.TestCase):
    def test_mcap_weights_respect_caps(self):
        codes = [f"sh.{600000 + i}" for i in range(80)]
        inds = ["银行Ⅱ", "半导体", "电力", "白酒Ⅱ", "软件开发"]
        rng = np.random.default_rng(7)
        rows = []
        for i, code in enumerate(codes):
            rows.append({
                "date": "2026-12-31", "code": code, "eligible_ic": 1,
                "amount_20": float(100 - i), "fwd_20": 0.01,
                "industry": inds[i % len(inds)],
                "float_mcap": float(1e11 * (1 + 10 * (i == 0) + 0.01 * i)),
                "score": float(100 - i),
            })
        d = pd.DataFrame(rows)
        sel = [{"factor": "bp", "sign": 1, "weight": 1.0}]
        # use an existing column as score carrier; _score_and_select computes from factors
        for f in ["bp", "ret_20", "vol_20", "amount_20", "roe_ttm"]:
            d[f] = d["score"].to_numpy()
        pool, picks = _score_and_select(d, "2026-12-31", sel, universe_top=60, hold_n=20,
                                        universe_col="float_mcap")
        self.assertEqual(len(picks), 20)
        self.assertAlmostEqual(float(picks["weight"].sum()), 1.0, places=10)
        self.assertLessEqual(float(picks["weight"].max()), MAX_STOCK_WEIGHT + 1e-6)
        ind_w = picks.groupby("industry")["weight"].sum()
        self.assertLessEqual(float(ind_w.max()), MAX_INDUSTRY_WEIGHT + 1e-6)

    def test_turnover_and_bootstrap(self):
        turnover, cost = _turnover_cost({"a": 0.5, "b": 0.5}, {"a": 0.5, "c": 0.5})
        self.assertAlmostEqual(turnover, 1.0, places=12)
        self.assertAlmostEqual(cost, 0.5 * 0.00075 + 0.5 * 0.00125, places=12)
        p = _block_bootstrap_p(np.array([0.01, 0.02, 0.01, 0.0, 0.03, 0.01, 0.02, 0.01]), block=2, reps=99)
        self.assertTrue(p is None or 0.0 <= p <= 1.0)

    def test_bh(self):
        q = _bh([0.001, 0.01, 0.04, 0.03, 0.5])
        self.assertTrue(np.all((q >= 0) & (q <= 1)))
        self.assertLessEqual(q[0], 0.005 + 1e-12)


class OutputTests(unittest.TestCase):
    def test_v4_summary_schema(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "composite_enhance_v4.json"
        if not path.exists():
            self.skipTest("v4 output absent")
        d = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(d["schema"], "composite_enhance_v4")
        self.assertEqual(d["design"]["trial_count"], 6)
        self.assertIn("annual_update_quarterly_base", d["variants"])
        self.assertIn("quarterly_enhanced", d["variants"])
        self.assertIn("layer_absorption", d)
        self.assertGreaterEqual(len(d["caveats"]), 4)
        self.assertEqual(len(d["design"]["rebalance_modes"]), 3)


if __name__ == "__main__":
    unittest.main()
