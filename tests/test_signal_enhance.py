from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.pipeline import signal_enhance as se
from quantlab.pipeline import composite_enhance_v4 as v4

ROOT = Path(__file__).resolve().parents[1]


class SignalEnhanceMathTests(unittest.TestCase):
    def test_oriented_rank_sign(self) -> None:
        g = pd.DataFrame({"SUMP20": [0.1, 0.5, 0.9], "gap_open_20": [0.0, 0.01, 0.02]})
        r = se._oriented_rank(g, "SUMP20")
        self.assertTrue(r.iloc[0] > r.iloc[1] > r.iloc[2])
        r2 = se._oriented_rank(g, "gap_open_20")
        self.assertTrue(r2.iloc[0] < r2.iloc[1] < r2.iloc[2])

    def test_residualization_is_orthogonal_to_controls(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 6))
        Y = 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(size=200)
        res = se._residualize(Y, X)
        self.assertLess(abs(res.mean()), 1e-10)
        self.assertTrue(np.allclose(res @ X, 0.0, atol=1e-9))

    def test_build_scores_schema_and_cross_sectional_causality(self) -> None:
        rng = np.random.default_rng(3)
        dates = ["2022-01-31", "2022-02-28"]
        codes = [f"A{i:03d}" for i in range(80)]
        cols = list(v4.FACTORS) + [f for f, _, _ in se.ALL_INPUTS]
        rows = []
        for dt in dates:
            for c in codes:
                row = {"date": dt, "code": c, "fwd_20": rng.normal(0, 0.1),
                       "float_mcap": float(np.exp(rng.normal(22, 1)))}
                for col in cols:
                    row[col] = rng.normal()
                rows.append(row)
        d = pd.DataFrame(rows)
        # Missing values must be rank-filled with 0.5, not crash or drop rows.
        d.loc[d.index[::7], "gap_open_20"] = np.nan
        scores, ic, meta = se.build_scores(d, log=lambda *a, **k: None)
        self.assertEqual(set(scores.columns), {"date", "code", *se.COMPOSITES})
        self.assertTrue(np.isfinite(scores[se.COMPOSITES].to_numpy()).all())
        self.assertEqual(set(ic["signal"]), set(se.COMPOSITES) | {f for f, _, _ in se.ALL_INPUTS})
        self.assertEqual(set(meta["coverage"]), {f for f, _, _ in se.ALL_INPUTS})
        # E2 residuals are cross-sectionally centred by construction.
        for dt in dates:
            x = scores[scores["date"] == dt]["E2_family_res"]
            self.assertLess(abs(float(x.mean())), 1e-9)
        # Changing the second date must not change the first date's scores.
        d1 = d[d["date"] == dates[0]].copy()
        scores1, _, _ = se.build_scores(d1, log=lambda *a, **k: None)
        first = scores[scores["date"] == dates[0]].sort_values("code").reset_index(drop=True)
        second = scores1.sort_values("code").reset_index(drop=True)
        self.assertTrue(np.allclose(first[se.COMPOSITES].to_numpy(), second[se.COMPOSITES].to_numpy(), atol=1e-12))


class SignalEnhanceOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        p = ROOT / "reports" / "signal_enhance_study.json"
        if not p.exists():
            raise unittest.SkipTest("signal enhancement output absent")
        cls.d = json.loads(p.read_text(encoding="utf-8"))
        cls.ic = pd.read_csv(ROOT / "reports" / "signal_enhance_monthly_ic.csv")

    def test_schema_primary_and_causality(self) -> None:
        d = self.d
        self.assertEqual(d["schema"], "signal_enhance_study_v1")
        self.assertEqual(d["primary_signal"], "E2_family_res")
        self.assertTrue(d["causality_audit"]["pass"])
        for f in se.NEW_SIGNAL_NAMES:
            self.assertIn(f, d["signal_stats"])
        for c in se.COMPOSITES:
            self.assertIn(c, d["signal_stats"])
        self.assertIn("incremental_ic", d["signal_stats"][se.PRIMARY])
        self.assertEqual(len(self.ic), d["data"]["n_dates"] * (len(se.COMPOSITES) + len(se.ALL_INPUTS)))

    def test_portfolio_variants_and_v6_baseline(self) -> None:
        d = self.d
        self.assertEqual(len(d["portfolio"]["strategies"]), 10)
        for v in se.COMPOSITES:
            for p in ("high", "balanced"):
                self.assertIn(f"{v}_{p}", d["portfolio"]["strategies"])
        self.assertAlmostEqual(d["portfolio"]["strategies"]["v6_high"]["all"]["cagr"], 0.2507, places=4)
        self.assertAlmostEqual(d["portfolio"]["strategies"]["v6_balanced"]["all"]["cagr"], 0.2330, places=4)
        self.assertEqual(d["portfolio"]["v6_benchmark_check"]["high"]["abs_diff"], 0.0)
        self.assertEqual(d["portfolio"]["v6_benchmark_check"]["balanced"]["abs_diff"], 0.0)
        for key, comp in d["portfolio"]["comparisons"].items():
            self.assertEqual(comp["benchmark"], "v6_" + key.rsplit("_", 1)[1])

    def test_outputs_exist(self) -> None:
        for name in ("signal_enhance_picks.csv", "signal_enhance_trades.csv", "signal_enhance_monthly_ic.csv"):
            p = ROOT / "reports" / name
            self.assertTrue(p.exists(), name)
            self.assertGreater(p.stat().st_size, 0, name)
        e2 = self.d["signal_stats"][se.PRIMARY]
        self.assertIsNotNone(e2["incremental_ic"])
        self.assertEqual(self.d["primary_signal_success"],
                         bool(e2["incremental_ic"] > 0.0196 and all(
                             e2["incremental_ic"] > (self.d["signal_stats"][n]["incremental_ic"] or -9)
                             for n in ("B0_raw", "B0_res", "E1_family"))))

    def test_pages_and_registry_show_signal_enhancement(self) -> None:
        ft_p = ROOT / "reports" / "factors.html"
        ml_p = ROOT / "reports" / "ml.html"
        if not ft_p.exists() or not ml_p.exists():
            self.skipTest("rendered pages absent")
        ft = ft_p.read_text(encoding="utf-8")
        mt = ml_p.read_text(encoding="utf-8")
        self.assertIn("信号增强", ft)
        self.assertIn("0.0323", ft)
        self.assertIn("信号增强", mt)
        self.assertIn("4.60%", mt)
        rp = ROOT / "data_lake" / "factors" / "FACTOR_REGISTRY.json"
        reg = json.loads(rp.read_text(encoding="utf-8"))
        if reg.get("signal_enhance"):
            self.assertEqual(reg["signal_enhance"]["primary_signal"], "E2_family_res")
            self.assertTrue(reg["signal_enhance"]["primary_signal_success"])
            self.assertEqual(sum(1 for e in reg["factors"] if e.get("allowed_in_new_research")), 0)
            self.assertEqual(json.loads((ROOT / "data_lake" / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))["active"], [])


if __name__ == "__main__":
    unittest.main()
