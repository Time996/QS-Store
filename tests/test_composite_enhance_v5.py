import json
import unittest
from pathlib import Path

import pandas as pd

from quantlab.pipeline.composite_enhance_v4 import FAMILIES, _score_and_select, _select_factors
from quantlab.pipeline.composite_enhance_v5 import (
    CORE_FAMILIES,
    CYCLES,
    PER_FAMILY,
    _nearest_dec,
    _signals,
)


def _month_ends(start="2021-01-01", end="2026-12-31"):
    idx = pd.bdate_range(start, end)
    return pd.Series(idx, index=idx.to_period("M")).groupby(level=0).max().dt.strftime("%Y-%m-%d").tolist()


class CycleTests(unittest.TestCase):
    def test_signal_counts_for_all_cycles(self):
        me = _month_ends()
        expected = {"monthly": 48, "quarterly": 16, "semi_annual": 8, "annual": 4, "two_year": 2}
        for cycle, n in expected.items():
            self.assertEqual(len(_signals(me, cycle)), n, cycle)
        self.assertEqual(_signals(me, "two_year"), ["2022-12-30", "2024-12-31"])

    def test_annual_reselection_dates_have_no_lookahead(self):
        me = _month_ends()
        self.assertEqual(_nearest_dec(me, "2023-01-31", "monthly"), "2022-12-30")
        self.assertEqual(_nearest_dec(me, "2026-09-30", "quarterly"), "2025-12-31")
        self.assertEqual(_nearest_dec(me, "2025-12-31", "quarterly"), "2025-12-31")
        self.assertEqual(_nearest_dec(me, "2024-12-31", "two_year"), "2024-12-31")


class CoreSelectionTests(unittest.TestCase):
    def _ic(self, dates):
        vals = {
            "bp": 0.08, "ocf_yield": 0.07, "ep_ttm": 0.06,
            "vol_20": -0.09, "vol_60": -0.08, "range_20": -0.07,
            "amount_20": -0.05, "roe_ttm": 0.02, "ret_20": 0.01,
        }
        rows = []
        for i, d in enumerate(dates):
            for f, val in vals.items():
                rows.append({"date": d, "factor": f, "ic": val + 0.0005 * (i % 4)})
        return pd.DataFrame(rows)

    def test_value_low_risk_top3_and_no_lookahead(self):
        dates = _month_ends("2021-01-01", "2023-02-28")
        train = dates[:24]
        states = pd.DataFrame({"date": dates, "state": ["risk_on"] * len(dates)})
        ic = self._ic(dates)
        sel, _meta = _select_factors(ic, train, "risk_on", states, pd.DataFrame(),
                                     families=CORE_FAMILIES, per_family=PER_FAMILY)
        self.assertEqual(len(sel), 6)
        self.assertEqual({x["family"] for x in sel}, set(CORE_FAMILIES))
        self.assertLessEqual(set(x["factor"] for x in sel),
                             set(FAMILIES["value"]) | set(FAMILIES["low_risk"]))
        self.assertEqual(sum(1 for x in sel if x["family"] == "value"), 3)
        self.assertEqual(sum(1 for x in sel if x["family"] == "low_risk"), 3)
        got = {x["factor"]: x["sign"] for x in sel}
        self.assertEqual(got["bp"], 1)
        self.assertEqual(got["vol_20"], -1)
        self.assertAlmostEqual(sum(x["weight"] for x in sel), 1.0, places=12)
        # A future observation after the training window must not change selection.
        future = pd.DataFrame([{"date": dates[24], "factor": "bp", "ic": -0.5}])
        sel2, _ = _select_factors(pd.concat([ic, future], ignore_index=True), train, "risk_on",
                                  states, pd.DataFrame(), families=CORE_FAMILIES, per_family=PER_FAMILY)
        self.assertEqual({x["factor"]: x["sign"] for x in sel2}, got)


class ProfileTests(unittest.TestCase):
    def _universe(self):
        inds = ["银行Ⅱ", "炼化及贸易", "基础建设", "白酒Ⅱ", "电力", "通信设备"]
        rows = []
        for i in range(120):
            rows.append({
                "date": "2026-12-31", "code": f"sh.{600000 + i}", "eligible_ic": 1,
                "amount_20": float(1000 - i), "fwd_20": 0.01,
                "industry": inds[i % len(inds)],
                "float_mcap": float(1e11 * (1 + (i % 20) * 0.1)),
                "bp": float(120 - i), "vol_20": float(i),
            })
        return pd.DataFrame(rows)

    def test_high_and_balanced_profiles_respect_caps(self):
        d = self._universe()
        sel = [{"factor": "bp", "sign": 1, "weight": 0.5},
               {"factor": "vol_20", "sign": -1, "weight": 0.5}]
        for profile, stock_cap, ind_cap in [("high", 0.10, 0.50), ("balanced", 0.05, 0.20)]:
            _pool, picks = _score_and_select(
                d, "2026-12-31", sel, universe_top=100, hold_n=30, universe_col="float_mcap",
                neutralize_industry=False, apply_caps=True,
                max_stock_weight=stock_cap, max_industry_weight=ind_cap)
            self.assertEqual(len(picks), 30, profile)
            self.assertAlmostEqual(float(picks["weight"].sum()), 1.0, places=8)
            self.assertLessEqual(float(picks["weight"].max()), stock_cap + 1e-6, profile)
            self.assertLessEqual(float(picks.groupby("industry")["weight"].sum().max()),
                                 ind_cap + 1e-6, profile)


class OutputTests(unittest.TestCase):
    def test_v5_summary_schema_and_concentration(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "composite_enhance_v5.json"
        if not path.exists():
            self.skipTest("v5 output absent")
        d = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(d["schema"], "composite_enhance_v5")
        self.assertEqual(d["design"]["trial_count"], len(CYCLES) * 2)
        self.assertEqual(set(d["design"]["cycles"]), set(CYCLES))
        self.assertIn("quarterly_high", d["variants"])
        self.assertIn("quarterly_balanced", d["variants"])
        self.assertEqual(len(d["variants"]), 10)
        for name, v in d["variants"].items():
            for key in ("all", "val_2023", "posthoc_2024_2026", "cycles_by_year",
                        "cycles_by_state", "cycles_by_hhi", "concentration", "mdd_monthly_path"):
                self.assertIn(key, v, name)
        self.assertLessEqual(d["variants"]["quarterly_high"]["concentration"]["max_stock_weight_observed"], 0.10)
        self.assertLessEqual(d["variants"]["quarterly_balanced"]["concentration"]["max_stock_weight_observed"], 0.05)
        # Validation/post-hoc periods must not misclassify the 2-year 2023-24 period.
        self.assertEqual(d["variants"]["quarterly_high"]["val_2023"]["periods"], 4)
        self.assertEqual(d["variants"]["quarterly_high"]["posthoc_2024_2026"]["periods"], 12)
        self.assertEqual(d["variants"]["annual_high"]["val_2023"]["periods"], 1)
        self.assertEqual(d["variants"]["two_year_high"]["val_2023"], {})
        self.assertEqual(d["variants"]["two_year_high"]["posthoc_2024_2026"]["periods"], 1)
        self.assertEqual(len(d["factor_history"]), 4)
        self.assertEqual(d["factor_selection_meta"]["2022-12-30"]["n_selected"], 4)
        self.assertEqual(d["factor_selection_meta"]["2023-12-29"]["n_selected"], 4)
        self.assertTrue(d["factor_selection_meta"]["2024-12-31"]["fdr_fallback"])
        self.assertTrue(d["factor_selection_meta"]["2025-12-31"]["fdr_fallback"])
        self.assertLess(d["variants"]["quarterly_high"]["mdd_monthly_path"], 0.0)
        self.assertIn("2023-24", d["variants"]["two_year_high"]["yearly"])
        self.assertIn("2025-26", d["variants"]["two_year_high"]["yearly"])
        # Monthly-path points are labeled by the month-end they value.
        mp = d["variants"]["quarterly_high"]["monthly_path"]
        self.assertEqual(mp[0]["date"], "2023-01-31")
        self.assertEqual(mp[-1]["date"], "2026-12-31")
        self.assertAlmostEqual(mp[-1]["nav"], 1 + d["variants"]["quarterly_high"]["all"]["total"], places=4)
        self.assertGreaterEqual(len(d["caveats"]), 5)
        self.assertIsNotNone(d["variants"]["quarterly_high"]["all"]["mdd"])


if __name__ == "__main__":
    unittest.main()
