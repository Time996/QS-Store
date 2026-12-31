import unittest

import numpy as np
import pandas as pd

from quantlab.factorlab.health import add_flags, build, redundancy


def _synthetic():
    rows = [
        # candidate: economic + stable + recent + coverage
        dict(factor="a", horizon=20, ic=0.06, coverage=0.95, high=0.008, size_adj=0.006,
             ic_adjusted_p=0.001, high_adjusted_p=0.01, size_adj_adjusted_p=0.02,
             years_positive=6, recent=0.004, family="price_volume", train_sign=1),
        # candidate but same yearly path as a -> one redundant cluster
        dict(factor="b", horizon=20, ic=0.06, coverage=0.95, high=0.007, size_adj=0.005,
             ic_adjusted_p=0.001, high_adjusted_p=0.01, size_adj_adjusted_p=0.02,
             years_positive=6, recent=0.004, family="price_volume", train_sign=1),
        # watch: high marginal, not passed after correction
        dict(factor="c", horizon=20, ic=0.02, coverage=0.95, high=0.003, size_adj=0.001,
             ic_adjusted_p=0.20, high_adjusted_p=0.08, size_adj_adjusted_p=0.20,
             years_positive=5, recent=0.002, family="price_volume", train_sign=1),
        # weak: significant IC but no economic spread
        dict(factor="d", horizon=20, ic=0.09, coverage=0.95, high=-0.001, size_adj=-0.001,
             ic_adjusted_p=0.001, high_adjusted_p=0.80, size_adj_adjusted_p=0.80,
             years_positive=2, recent=-0.001, family="price_volume", train_sign=1),
    ]
    years = []
    for factor in ("a", "b", "c", "d"):
        for i, year in enumerate(range(2020, 2027)):
            if factor == "a":
                ic, hi = 0.05 + i * 0.001, 0.004
            elif factor == "b":
                ic, hi = 0.05 + i * 0.001, 0.004
            elif factor == "c":
                ic, hi = (-1) ** i * 0.02, 0.001
            else:
                ic, hi = 0.08, -0.001
            years.append(dict(factor=factor, horizon=20, date=year, weeks=50,
                              rank_ic=ic, high=hi, low=-hi, size_adj=hi,
                              coverage=0.95))
    return pd.DataFrame(rows), pd.DataFrame(years)


class FactorHealthTests(unittest.TestCase):
    def test_flags_need_economics_not_just_ic(self):
        factors, years = _synthetic()
        out = add_flags(factors)
        d = out.set_index("factor")
        self.assertTrue(d.loc["a", "candidate"])
        self.assertTrue(d.loc["b", "candidate"])
        self.assertFalse(d.loc["c", "candidate"])
        self.assertTrue(d.loc["c", "watch"])
        self.assertFalse(d.loc["d", "candidate"])
        self.assertEqual(d.loc["d", "status"], "weak")

    def test_redundancy_groups_duplicate_paths(self):
        factors, years = _synthetic()
        red = redundancy(years).set_index("factor")
        self.assertEqual(red.loc["a", "cluster"], red.loc["b", "cluster"])
        self.assertNotEqual(red.loc["a", "cluster"], red.loc["c", "cluster"])
        self.assertGreater(red.loc["a", "max_abs_ic_corr"], 0.99)

    def test_build_merges_stability_and_summary(self):
        factors, years = _synthetic()
        report, red, summary = build(factors, years)
        self.assertEqual(len(report), 4)
        self.assertEqual(summary["candidates"], 2)
        self.assertTrue({"ic_year_mean", "cluster"}.issubset(report.columns))
        self.assertEqual(len(red), 4)
        self.assertIn("candidate_names", summary)

    def test_yearly_stability_requires_period(self):
        factors, years = _synthetic()
        red = redundancy(years[years.horizon == 20]).set_index("factor")
        self.assertTrue((red["cluster"] >= 1).all())
        self.assertTrue(np.isfinite(red.loc["a", "max_abs_ic_corr"]))
        self.assertTrue(np.isnan(red.loc["d", "max_abs_ic_corr"]))


if __name__ == "__main__":
    unittest.main()
