import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.risk_portfolio import RiskPolicy, budgets, quotas, select, versus_indices, CODES


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.f = pd.DataFrame(dict(sid=np.arange(100), size=np.linspace(-1, 1, 100),
                                   adv=np.arange(100)+1, fusion=-np.arange(100)))
        self.old = np.zeros(100)
        self.old[-10:] = 100

    def test_quota_capacity_and_order_invariance(self):
        self.assertEqual(quotas([0, 0, 1, 1, 2], 4), {0: 2, 1: 1, 2: 1})
        for group in ("size", "amount", "both"):
            p = RiskPolicy("sample", count=10, retain=20, bucket=group)
            x = select(self.f, p, self.old, None)
            y = select(self.f.sample(frac=1, random_state=11), p, self.old, None)
            self.assertEqual(list(x), list(y))
            self.assertEqual(list(x), [0,1,20,21,40,41,60,61,80,81])
            self.assertAlmostEqual(sum(x.values()), .99)
            self.assertAlmostEqual(sum(select(self.f.iloc[:3], p, self.old, None).values()), .297)

    def test_forced_exits_and_replacements(self):
        p = RiskPolicy("sample", count=10, retain=20, replacements=2)
        self.assertEqual(list(select(self.f, p, self.old, None)), [0, 1, *range(90,98)])
        self.assertEqual(list(select(self.f.iloc[:93], p, self.old, None)), [*range(7),90,91,92])

    def test_yesterday_risk_only(self):
        r = pd.Series(np.sin(np.arange(100))*.015)
        change = r.copy()
        change.loc[80:] = .3
        self.assertTrue(np.array_equal(budgets(change)[60:81], budgets(r)[60:81]))
        self.assertLess(budgets(change)[81], budgets(r)[81])
        self.assertTrue(budgets(r)[:60].isna().all())

    def test_common_interval(self):
        t = pd.date_range("2020-01-01", periods=5)
        f = pd.DataFrame({"date": t, "model": "fund", "ret": [.8,.01,0.,.03,-.01]})
        b = pd.DataFrame({k: [np.nan,.02,-.01,.01,0.] for k in CODES}, index=t)
        summary = versus_indices(f, b)
        self.assertTrue((summary.n == 4).all())
        self.assertTrue(np.allclose(summary.net, 1.01*1.03*.99-1))
        b.iloc[2, 1] = np.nan
        with self.assertRaises(ValueError):
            versus_indices(f, b)
