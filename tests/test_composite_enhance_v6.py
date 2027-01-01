import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.pipeline.composite_enhance_v4 import _score_and_select
from quantlab.pipeline.composite_enhance_v6 import (
    DSR_TRIALS,
    GRID_TRIALS,
    HOLD_N,
    PROFILES,
    TRIALS,
    UNIVERSE_TOP,
)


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

    def test_v6_profiles_respect_new_caps(self):
        d = self._universe()
        sel = [{"factor": "bp", "sign": 1, "weight": 0.5},
               {"factor": "vol_20", "sign": -1, "weight": 0.5}]
        for profile, pcfg in PROFILES.items():
            _pool, picks = _score_and_select(
                d, "2026-12-31", sel, universe_top=UNIVERSE_TOP, hold_n=HOLD_N,
                universe_col="float_mcap", neutralize_industry=False, apply_caps=True,
                max_stock_weight=pcfg["max_stock"], max_industry_weight=pcfg["max_industry"])
            self.assertEqual(len(picks), HOLD_N, profile)
            self.assertAlmostEqual(float(picks["weight"].sum()), 1.0, places=8)
            self.assertLessEqual(float(picks["weight"].max()), pcfg["max_stock"] + 1e-6, profile)
            self.assertLessEqual(float(picks.groupby("industry")["weight"].sum().max()),
                                 pcfg["max_industry"] + 1e-6, profile)
        self.assertGreater(PROFILES["high"]["max_stock"], PROFILES["balanced"]["max_stock"])
        self.assertGreater(PROFILES["high"]["max_industry"], PROFILES["balanced"]["max_industry"])


class OutputTests(unittest.TestCase):
    def test_v6_schema_and_universal_improvement(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "reports" / "composite_enhance_v6.json"
        if not path.exists():
            self.skipTest("v6 output absent")
        d = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(d["schema"], "composite_enhance_v6")
        self.assertEqual(len(d["variants"]), 10)
        self.assertEqual(d["design"]["trial_count"], TRIALS)
        self.assertEqual(d["design"]["construction_grid_trials"], GRID_TRIALS)
        self.assertEqual(d["design"]["dsr_trials"], DSR_TRIALS)
        self.assertEqual(TRIALS, 10)
        self.assertEqual(GRID_TRIALS, 60)
        self.assertEqual(DSR_TRIALS, 70)
        for name, v in d["variants"].items():
            for key in ("all", "val_2023", "posthoc_2024_2026", "mdd_monthly_path", "monthly_path",
                        "concentration", "yearly", "cycles_by_state", "cycles_by_hhi"):
                self.assertIn(key, v, name)
            c = v["concentration"]
            cap = PROFILES[v["profile"]]["max_stock"]
            self.assertLessEqual(c["max_stock_weight_observed"], cap + 1e-6, name)
        # Monthly path labels are month-end values; last point equals 1 + total.
        mp = d["variants"]["quarterly_high"]["monthly_path"]
        self.assertEqual(mp[0]["date"], "2023-01-31")
        self.assertEqual(mp[-1]["date"], "2026-12-31")
        self.assertAlmostEqual(mp[-1]["nav"], 1 + d["variants"]["quarterly_high"]["all"]["total"], places=4)
        # Every reported v6 variant improves CAGR over the matching v5 variant.
        v5 = json.loads((root / "reports" / "composite_enhance_v5.json").read_text(encoding="utf-8"))
        self.assertEqual(len(d["comparison_to_v5"]), 10)
        for name, v in d["comparison_to_v5"].items():
            self.assertGreater(v["delta_cagr"], 0, name)
            self.assertAlmostEqual(d["variants"][name]["all"]["cagr"] - v5["variants"][name]["all"]["cagr"],
                                   v["delta_cagr"], places=3)
        # The concentrated high profile is more bank-heavy than balanced; both exceed v5.
        qh, qb = d["variants"]["quarterly_high"], d["variants"]["quarterly_balanced"]
        self.assertGreater(qh["concentration"]["bank_avg_weight"],
                           qb["concentration"]["bank_avg_weight"])
        self.assertGreater(qh["concentration"]["bank_avg_weight"],
                           v5["variants"]["quarterly_high"]["concentration"]["bank_avg_weight"])
        self.assertGreater(qb["concentration"]["bank_avg_weight"],
                           v5["variants"]["quarterly_balanced"]["concentration"]["bank_avg_weight"])
        # Factor engine is unchanged from v5 (same selections/history).
        self.assertEqual(d["factor_selection_meta"], v5["factor_selection_meta"])
        self.assertEqual(len(d["factor_history"]), 4)
        self.assertGreaterEqual(len(d["caveats"]), 8)


if __name__ == "__main__":
    unittest.main()
