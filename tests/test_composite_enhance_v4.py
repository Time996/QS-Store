import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from quantlab.pipeline.composite_enhance_v4 import (
    FAMILIES,
    MAX_INDUSTRY_WEIGHT,
    MAX_STOCK_WEIGHT,
    _bh,
    _block_bootstrap_p,
    _period_returns,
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

    def test_fdr_q_threshold_is_actually_enforced(self):
        # bp is strongly significant; vol_20 has |t|>1 and |IC|>0.01 but q>0.10.
        # The old precedence bug admitted the latter; it must be excluded now.
        dates = pd.bdate_range("2021-01-29", periods=24, freq="ME").strftime("%Y-%m-%d").tolist()
        rows = []
        for i, d in enumerate(dates):
            rows.append({"date": d, "factor": "bp", "ic": 0.15 + 0.002 * ((i % 5) - 2)})
            rows.append({"date": d, "factor": "vol_20", "ic": -0.015 + 0.05 * ((i % 7) - 3)})
        ic = pd.DataFrame(rows)
        states = _states(dates)
        sel, meta = _select_factors(ic, dates, "risk_on", states, pd.DataFrame())
        self.assertEqual([x["factor"] for x in sel], ["bp"])
        self.assertFalse(meta["fdr_fallback"])
        self.assertEqual(meta["n_fdr_pass"], 1)
        self.assertLessEqual(sel[0]["q_bh"], 0.10)

    def test_fdr_fallback_when_nothing_passes(self):
        dates = pd.bdate_range("2021-01-29", periods=24, freq="ME").strftime("%Y-%m-%d").tolist()
        rows = []
        for i, d in enumerate(dates):
            rows.append({"date": d, "factor": "bp", "ic": 0.012 + 0.06 * ((i % 5) - 2)})
            rows.append({"date": d, "factor": "vol_20", "ic": -0.012 + 0.06 * ((i % 7) - 3)})
        sel, meta = _select_factors(pd.DataFrame(rows), dates, "risk_on", _states(dates), pd.DataFrame())
        self.assertTrue(meta["fdr_fallback"])
        self.assertEqual(meta["n_fdr_pass"], 0)
        self.assertEqual({x["factor"] for x in sel}, {"bp", "vol_20"})


class ForwardReturnTests(unittest.TestCase):
    def test_forward_returns_use_unfiltered_panel(self):
        me = ["2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30"]
        # d contains only the signal-date eligible row; future months are absent.
        d = pd.DataFrame([{
            "date": "2024-01-31", "code": "sh.600000", "eligible_ic": 1,
            "amount_20": 1.0, "float_mcap": 1e11, "industry": "银行Ⅱ", "fwd_20": 0.10,
        }])
        fwd = pd.DataFrame([
            {"date": "2024-01-31", "code": "sh.600000", "fwd_20": 0.10},
            {"date": "2024-02-29", "code": "sh.600000", "fwd_20": 0.05},
            {"date": "2024-03-29", "code": "sh.600000", "fwd_20": 0.02},
        ])
        # Exact total-return index at the four period boundaries.  The monthly
        # fwd_20 values above deliberately do NOT compound to the same result:
        # chaining them would give 1.10*1.05*1.02 (the old, incorrect method).
        total_return_index = pd.DataFrame(
            {"sh.600000": [100.0, 110.0, 104.5, 106.59]}, index=me)
        # Exercise the real SQL query without reading or creating a private database.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.db"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE index_daily (date TEXT, index_code TEXT, close REAL)")
                db.executemany("INSERT INTO index_daily VALUES (?, ?, ?)", [
                    (me[0], "000300", 100.), (me[3], "000300", 105.), (me[3], "000905", 91.),
                ])
                db.commit()
            with patch("quantlab.pipeline.composite_enhance_v4.LEGACY_DB", path):
                rets, _ = _period_returns(d, "2024-01-31", ["sh.600000"], {"sh.600000": 1.0},
                                          me, 3, universe_top=1, universe_col="float_mcap",
                                          fwd_panel=fwd, total_return_index=total_return_index)
        self.assertAlmostEqual(rets["gross"], 0.0659, places=10)
        self.assertNotAlmostEqual(rets["gross"], 1.10 * 1.05 * 1.02 - 1.0, places=4)
        self.assertAlmostEqual(rets["hs300"], 0.05, places=10)
        self.assertEqual(rets["missing_fwd"], 0)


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
        # Known BH values for [0.001, 0.04, 0.03, 0.5].
        np.testing.assert_allclose(_bh([0.001, 0.04, 0.03, 0.5]),
                                   [0.004, 0.0533333333, 0.0533333333, 0.5], atol=1e-9)
        # Order invariance: q must stay attached to its own p-value.
        np.testing.assert_allclose(_bh([0.2, 0.001]), [0.2, 0.002], atol=1e-12)
        np.testing.assert_allclose(_bh([0.001, 0.2]), [0.002, 0.2], atol=1e-12)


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
        self.assertIn("fdr_rule", d["design"])
        self.assertIn("mdd_definition", d["design"])
        self.assertEqual(d["selection_summary"]["annual_update_quarterly_base"]["fdr_fallback_rebalances"], 0)


if __name__ == "__main__":
    unittest.main()
