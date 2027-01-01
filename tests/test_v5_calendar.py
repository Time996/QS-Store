import numpy as np
import pandas as pd
import pytest

from quantlab.crossmarket.v5_calendar import (
    clock_diagnostics, ends, load_plan, old_cost, reprice, summary, weights,
)


def test_short_month_reuses_a_move_and_long_month_loses_one():
    days = pd.bdate_range("2022-12-01", periods=41)
    me = days[[0, 19, 40]]
    table = clock_diagnostics(days, me)
    assert table.duplicate.tolist() == [1, 0]
    assert table.omitted.tolist() == [0, 1]
    mark = pd.DataFrame({"x": np.ones(len(days))}, index=days)
    mark.iloc[20:, 0] *= 1.1
    mark.iloc[40:, 0] *= .8
    plan = {days[0]: pd.Series({"x": 1.})}
    stitched = reprice(mark, me, plan, fixed=True)
    aligned = reprice(mark, me, plan, fixed=False)
    assert np.prod(1.+stitched) == pytest.approx(.99925*1.1**2)
    assert np.prod(1.+aligned) == pytest.approx(.99925*1.1*.8)
    with pytest.raises(ValueError, match="incomplete"):
        reprice(mark, days[[0, 21, 40]], plan, fixed=True)


def test_only_the_initial_target_is_charged_and_weights_drift():
    days = pd.bdate_range("2023-02-01", periods=41)
    me = days[[0, 20, 40]]
    curve = pd.DataFrame({"x": [1., 2., 4.], "y": [1., 1., 1.]}, index=me)
    plan = {me[0]: pd.Series({"x": .5, "y": .5})}
    paths = [reprice(curve.reindex(days).ffill(), me, plan, fixed=k) for k in (False, True)]
    np.testing.assert_allclose(paths[0], paths[1])
    assert np.prod(1.+paths[0]) == pytest.approx(.99925*2.5)
    assert old_cost(pd.Series({"y": 1.}), pd.Series({"x": 1.})) == pytest.approx(.002)
    assert summary([-.25, .04, .1])["monthly_drawdown"] == pytest.approx(-.25)


def test_published_weights_are_checked_even_when_count_would_look_right():
    names = pd.Index(["SH600000", "SZ002130"])
    raw = '{"sh.600000":0.5,"sz.002130":0.5}'
    assert weights(raw, .5, names, 2).index.equals(names)
    for invalid in (raw.replace(".5", ".6"), raw.replace("sh.", "SH."),
                    raw.replace("002130", "111111"), raw.replace("sz.002130", "sh.600000")):
        with pytest.raises(ValueError):
            weights(invalid, .5, names, 2)


def test_incomplete_calendar_or_replaced_plan_stops_the_run(tmp_path):
    with pytest.raises(ValueError, match="Incomplete"):
        ends(pd.bdate_range("2023-01-01", "2026-11-30"))
    path = tmp_path / "plans.csv"
    path.write_text("picks,weights\n")
    with pytest.raises(ValueError, match="archived"):
        load_plan(path, pd.DatetimeIndex([]), pd.Index([]))


def test_quarterly_and_annual_training_have_independent_cutoffs():
    days = pd.DatetimeIndex(["2024-05-31", "2024-06-28", "2024-12-31"])
    x = clock_diagnostics(days, days)
    assert x.incomplete_on_quarter_update.tolist() == [True, True]
    assert x.incomplete_on_annual_update.tolist() == [False, True]
    with pytest.raises(ValueError, match="Inconsistent"):
        clock_diagnostics(days, days[::-1])
