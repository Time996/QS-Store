import numpy as np
import pandas as pd
import pytest

from quantlab.crossmarket.decision_review import attach, calibration


def test_strict_alignment_and_calibration():
    base = pd.DataFrame(dict(t=[1, 1], sid=[1, 2]))
    with pytest.raises(ValueError):
        attach(base, base.assign(pred=[0., 1.]).iloc[::-1], ("pred",))
    t = pd.DatetimeIndex(["2020-02-04"]*10)
    p = np.r_[np.zeros(5), np.ones(5)]
    a = calibration(t, -.1*p, p, np.ones(10)*.5)
    complete = a.loc[(a.year=="all") & (a.bucket==0)].iloc[0]
    assert complete.skill == 1 and complete.observed == .5 and complete.n == 10
    with pytest.raises(ValueError):
        calibration(t, -.1*p, p+1, np.ones(10)*.5)


def test_checked_stream_matches_retained_children(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    from quantlab.brokerage import STANDARD
    from quantlab.crossmarket import capacity
    from quantlab.crossmarket.risk_portfolio import RiskPolicy
    from tests.test_capacity_route import route
    from tests.test_crossmarket_book import day

    market = SimpleNamespace(dates=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
                             symbols=pd.Index(["SZ002130"]))
    monkeypatch.setattr(capacity, "sessions", lambda m, basic: enumerate([day(i, n=1) for i in range(2)]))
    monkeypatch.setattr(capacity.Route, "for_session", lambda *a: route([[10000, 40000]]))
    case = capacity.Experiment("window", RiskPolicy("main", "main", count=1), capital=50000, tariff=STANDARD)
    scores = pd.DataFrame(dict(t=[0], sid=[0], main=[.8]))
    args = market, scores, None, None
    rows = []
    paths, orders, fills = capacity.execute(*args, [case], audit=rows)
    assert orders is None and fills is None
    ref, _, retained = capacity.execute(*args, [replace(case, record=True)])
    pd.testing.assert_frame_equal(paths, ref)
    assert rows[0]["fees"] == pytest.approx(ref.fee.sum())
    assert rows[0]["children"] == 2 == len(retained)
    assert rows[0]["floor_hits"] == 2
    assert rows[0]["transfer"] == pytest.approx(.25)
    with pytest.raises(ValueError):
        capacity.execute(*args, [case], audit=rows)
    with pytest.raises(ValueError):
        capacity.execute(*args, [replace(case, tariff=None)], audit=[])


def test_growth_is_a_ratio_and_uses_the_same_dates():
    from quantlab.crossmarket.decision_book import growth_tests

    dates = pd.bdate_range("2024-11-01", "2025-03-10")
    frame = pd.concat([pd.DataFrame(dict(date=dates, ret=np.sin(np.arange(len(dates)))*.01 + v, model=k))
                       for k, v in (("a", .003), ("b", .001))])
    result = growth_tests(frame, (("a", "b"),)).iloc[0]
    assert result.annual_difference == pytest.approx(result.annual-result.benchmark_annual)
    assert result.annual_relative == pytest.approx((1+result.annual)/(1+result.benchmark_annual)-1)
    with pytest.raises(ValueError):
        growth_tests(frame.iloc[1:], (("a", "b"),))
