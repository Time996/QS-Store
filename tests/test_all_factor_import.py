from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from quantlab.pipeline import all_factor_import as afi


def _reference_ts_rank(x: pd.DataFrame, d: int) -> pd.DataFrame:
    def last_rank(window: np.ndarray) -> float:
        if not np.isfinite(window[-1]) or np.isfinite(window).sum() < max(2, d // 2):
            return np.nan
        return float(pd.Series(window).rank(pct=True).iloc[-1])

    return x.rolling(d, min_periods=max(2, d // 2)).apply(last_rank, raw=True)


def _reference_argmax(x: pd.DataFrame, d: int) -> pd.DataFrame:
    def argmax(window: np.ndarray) -> float:
        if np.isfinite(window).sum() < d:
            return np.nan
        return float(np.nanargmax(window) + 1)

    return x.rolling(d, min_periods=d).apply(argmax, raw=True)


class Alpha101FastHelperTests(unittest.TestCase):
    def test_fast_ts_helpers_match_original_semantics(self) -> None:
        from quantlab.alpha101 import _ts_argmax, _ts_rank

        rng = np.random.default_rng(7)
        x = pd.DataFrame(rng.normal(size=(75, 18)), columns=[f"c{i}" for i in range(18)])
        x = x.mask(rng.random(x.shape) < 0.12)
        x.iloc[:, 0] = np.nan
        for d in (5, 9, 10, 60):
            a = _reference_ts_rank(x, d)
            b = _ts_rank(x, d)
            self.assertTrue((a.isna() == b.isna()).all().all())
            self.assertLess(np.nanmax(np.abs(a.to_numpy() - b.to_numpy())), 1e-12)
        for d in (5, 9):
            a = _reference_argmax(x, d)
            b = _ts_argmax(x, d)
            self.assertTrue((a.isna() == b.isna()).all().all())
            self.assertLess(np.nanmax(np.abs(a.to_numpy() - b.to_numpy())), 1e-12)


class Alpha360Tests(unittest.TestCase):
    def test_lag_order_and_causality(self) -> None:
        dates = [f"2022-01-0{i + 2}" for i in range(6)]
        codes = ["A", "B", "C"]
        base = {f: pd.DataFrame(np.arange(18, dtype=float).reshape(6, 3), index=dates, columns=codes)
                for f in afi.ALPHA360_FIELDS}
        # Make each field distinguishable.
        for i, f in enumerate(afi.ALPHA360_FIELDS):
            base[f] = base[f] + i * 100.0
        frames = list(afi._alpha360_monthly(base, dates[2:5]))
        self.assertEqual(len(frames), 3)
        f2 = frames[0].set_index("code")
        self.assertEqual(f2.loc["A", "q360_open_00"], base["open"].loc[dates[2], "A"])
        self.assertEqual(f2.loc["A", "q360_open_01"], base["open"].loc[dates[1], "A"])
        self.assertEqual(f2.loc["A", "q360_open_02"], base["open"].loc[dates[0], "A"])
        self.assertAlmostEqual(f2.loc["A", "q360_volume_02"], base["volume"].loc[dates[0], "A"])
        # Lag 03 at the first target has only two prior observations -> NaN.
        self.assertTrue(pd.isna(f2.loc["A", "q360_open_03"]))
        # Changing future bars does not alter the earlier target snapshot.
        changed = {k: v.copy() for k, v in base.items()}
        changed["open"].loc[dates[3]:, :] = 999999.0
        f2b = next(afi._alpha360_monthly(changed, [dates[2]])).set_index("code")
        original0 = frames[0].loc[frames[0]["date"] == dates[2]].set_index("code")
        pd.testing.assert_frame_equal(original0, f2b)

    def test_alpha360_names_match_registry_shape(self) -> None:
        self.assertEqual(len(afi.ALPHA360_NAMES), 360)
        self.assertEqual(len(set(afi.ALPHA360_NAMES)), 360)
        self.assertEqual(afi.ALPHA360_NAMES[0], "q360_open_00")
        self.assertEqual(afi.ALPHA360_NAMES[-1], "q360_volume_59")


class Derived6SqlTests(unittest.TestCase):
    def test_null_pctchg_is_zero_return_and_20d_definitions(self) -> None:
        n = 300
        dates = pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d").tolist()
        # A: constant price, one null pctChg (suspension) inside the 250-day window.
        a_pct = [0.0] * n
        a_pct[100] = np.nan
        a = pd.DataFrame({
            "date": dates, "code": "A", "open": 100.0, "close": 100.0,
            "preclose": 100.0, "pctChg": a_pct,
        })
        # B: +1% daily, last day +10% (limit-up), flat open/preclose gap.
        b_pct = [1.0] * (n - 1) + [10.0]
        b_tr = np.cumprod(1.0 + np.asarray(b_pct) / 100.0) * 100.0
        b_close = np.concatenate([[100.0], b_tr[:-1]])
        b = pd.DataFrame({
            "date": dates, "code": "B", "open": b_close, "close": b_tr,
            "preclose": b_close, "pctChg": b_pct,
        })
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bars.parquet"
            pd.concat([a, b], ignore_index=True).to_parquet(path, index=False)
            old = afi.BARS
            afi.BARS = path
            try:
                con = duckdb.connect()
                try:
                    q = afi._derived6_query(cutoff=dates[-1], current_only=dates[-1])
                    out = con.execute(q).df().set_index("code")
                finally:
                    con.close()
            finally:
                afi.BARS = old
        self.assertAlmostEqual(float(out.loc["A", "mom_12_1"]), 0.0, places=12)
        self.assertEqual(float(out.loc["A", "trend_align"]), 0.0)
        self.assertTrue(pd.isna(out.loc["A", "vol_ratio"]))
        self.assertEqual(float(out.loc["A", "max_ret_20"]), 0.0)
        self.assertEqual(float(out.loc["A", "limit_up_20"]), 0.0)
        self.assertEqual(float(out.loc["A", "gap_open_20"]), 0.0)
        # B formulas computed independently from the daily return series.
        pct = np.asarray(b_pct)
        tr = np.cumprod(1.0 + pct / 100.0)
        mom = (tr[-1] / tr[-251] - 1.0) - (tr[-1] / tr[-21] - 1.0)
        self.assertAlmostEqual(float(out.loc["B", "mom_12_1"]), mom, places=10)
        self.assertEqual(float(out.loc["B", "max_ret_20"]), 10.0)
        self.assertAlmostEqual(float(out.loc["B", "limit_up_20"]), 0.05, places=12)
        v20 = np.std(pct[-20:], ddof=1) * np.sqrt(252.0)
        v60 = np.std(pct[-60:], ddof=1) * np.sqrt(252.0)
        self.assertAlmostEqual(float(out.loc["B", "vol_ratio"]), v20 / v60, places=10)
        self.assertAlmostEqual(float(out.loc["B", "gap_open_20"]), 0.0, places=12)


class ManifestAndUserTests(unittest.TestCase):
    def test_manifest_and_truncation_when_local_archive_present(self) -> None:
        mf = afi.EXT2_DIR / "manifest.json"
        if not mf.exists():
            self.skipTest("local fullA_ext_v2 manifest absent")
        import json
        m = json.loads(mf.read_text(encoding="utf-8"))
        self.assertEqual(m["schema"], "fullA_ext_v2")
        self.assertEqual(m["alpha360"]["n_factors"], 360)
        self.assertEqual(m["user_alpha"]["n_factors"], 107)
        self.assertEqual(m["alpha101"]["n_factors"], 22)
        self.assertEqual(m["derived6"]["n_factors"], 6)
        self.assertTrue(m["truncation_audit"]["pass"])
        for fam in ("alpha360", "alpha101", "derived6"):
            for cutoff, v in m["truncation_audit"][fam].items():
                self.assertTrue(v["pass"], (fam, cutoff, v["failed_factors"]))
                self.assertEqual(v["finite_mismatch"], 0)

    def test_user_features_exclude_banned_and_untested(self) -> None:
        manifest = afi.LAKE / "factors" / "user_alpha_v1" / "manifest.json"
        if not manifest.exists() or not afi.AUDIT_PATH.exists():
            self.skipTest("local user Alpha/PV cache manifest absent")
        names = afi.user_feature_names()
        self.assertEqual(len(names), 107)
        self.assertEqual(len(set(names)), 107)
        self.assertNotIn("Alpha183", names)
        self.assertNotIn("Alpha17", names)
        self.assertIn("Alpha1", names)
        self.assertTrue(any(n.startswith("PV_") for n in names))


if __name__ == "__main__":
    unittest.main()
