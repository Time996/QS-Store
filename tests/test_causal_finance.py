import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantlab.fullA_factors_v2 import point_in_time_reports
from quantlab.pit_finance import _normalize
from quantlab.risk.barra_lite import _load_panel, fit_risk_model


def filing(report, stamp, eps):
    return dict(code6="000001", report_date=report, effective_date=stamp, industry="test",
                quarter=str(pd.Period(report, freq="Q")), bps=1., roe=2., revenue_yoy=0.,
                gross_margin=2., net_profit_yoy=3., eps=eps, net_profit=eps, revenue=eps, ocf_ps=eps)


def replay(*events):
    return point_in_time_reports(pd.DataFrame(events)).set_index("effective_date")


class DisclosureTests(unittest.TestCase):
    def setUp(self):
        self.prior = filing("2023-03-31", "2023-04-19", 1)
        self.annual = filing("2023-12-31", "2024-04-10", 5)
        self.q1 = filing("2024-03-31", "2024-04-18", 2)

    def test_future_revision_does_not_overwrite_original(self):
        change = filing("2023-12-31", "2024-05-16", 9)
        old = replay(self.prior, self.annual, self.q1)
        new = replay(self.q1, change, self.prior, self.annual)
        pd.testing.assert_frame_equal(new.iloc[:3], old)
        self.assertEqual(new.loc["2024-04-18","eps_ttm"], 6)
        self.assertEqual(new.loc["2024-05-16","eps_ttm"], 10)
        self.assertEqual(new.loc["2024-05-16","report_date"], "2024-03-31")

    def test_late_release_and_same_day_components(self):
        annual = dict(self.annual, effective_date="2024-04-27")
        late = replay(annual, self.q1, self.prior)
        self.assertTrue(np.isnan(late.loc["2024-04-18","eps_ttm"]))
        self.assertEqual(late.loc["2024-04-27","eps_ttm"], 6)
        same = replay(annual, dict(self.q1,effective_date="2024-04-27"), self.prior)
        self.assertEqual(same.loc["2024-04-27","eps_ttm"], 6)
        with self.assertRaises(ValueError):
            replay(self.q1, self.prior, self.annual, dict(self.annual,eps=9))

    def test_old_capped_cache_and_missing_notices(self):
        rec = lambda f, day: dict(f, notice_date=day)
        out = replay(rec(self.prior, "2023-04-18"), rec(self.annual, "2024-05-31"),
                     rec(self.q1, "2024-04-17"))
        self.assertTrue(np.isnan(out.loc["2024-04-18","eps_ttm"]))
        self.assertEqual(out.loc["2024-06-01","eps_ttm"], 6)
        self.assertTrue(replay(rec(self.prior,None)).empty)

    def test_ingest_no_fallback_to_legal_deadline(self):
        cols = {"股票代码":["1","2","3"], "股票简称":["A","B","C"], "所处行业":["X"]*3,
                "最新公告日期":["2024-05-20",None,"2022-01-01"]}
        frame = _normalize(pd.DataFrame(cols), "20231231")
        self.assertEqual(frame.effective_date.iloc[0], "2024-05-21")
        self.assertTrue(frame.effective_date.iloc[1:].isna().all())


class RiskDateTests(unittest.TestCase):
    def test_perturb_only_future_returns_and_insert_halt(self):
        rng = np.random.default_rng(14)
        dates = pd.bdate_range("2022-01-03","2024-06-20")
        codes = 32
        cutoff = "2024-04-02"
        panel = pd.MultiIndex.from_product([dates.strftime("%Y-%m-%d"), [str(i) for i in range(codes)]],
                                           names=["date","code"]).to_frame(index=False)
        panel["eligible_ic"] = 1
        panel["industry"] = np.where(panel.code.astype(int) < 16, "A", "B")
        for key in ["amount_20","vol_20","ep_ttm","bp","roe_ttm","gross_margin","ret_250","ret_20","turn_20"]:
            panel[key] = rng.random(len(panel)) + 1.
        r = rng.normal(0., .01, (len(dates), codes))
        # One stock has not completed 20 observations since the February month end.
        excluded = (panel.code == "3") & panel.date.between("2024-03-01", "2024-03-15")
        with TemporaryDirectory() as td:
            path = Path(td)/"calendar.parquet"
            def fit(change):
                ret = r.copy()
                ret[dates > cutoff, :16] += change
                df = panel.copy()
                df["price"] = np.exp(ret.cumsum(axis=0)).ravel()
                df = df[~excluded].copy()
                df["fwd_20"] = df.groupby("code").price.shift(-20)/df.price - 1
                df.to_parquet(path, index=False)
                return fit_risk_model(cutoff, path, min_stocks=20)
            before, after = fit(0), fit(.025)
            self.assertEqual(before.factor_returns.index[-1], "2024-02-29")
            self.assertLessEqual(before.diagnostics["latest_observed_label"], cutoff)
            np.testing.assert_array_equal(before.factor_cov, after.factor_cov)
            pd.testing.assert_series_equal(before.specific_var, after.specific_var)
            saved = _load_panel(path, ["2024-02-29"], cutoff).set_index("code")
            self.assertTrue(pd.isna(saved.at["3","fwd_20"]))
            self.assertTrue(np.isfinite(saved.at["2","fwd_20"]))
            with self.assertRaisesRegex(ValueError, "missing"):
                fit_risk_model("2024-03-31", path, min_stocks=20)
