from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from quantlab.crossmarket import ml_cash_review as review
from quantlab.crossmarket.v5_calendar import FIRST, LAST, ends
from quantlab.crossmarket.windows import CELLS
from quantlab.intraday.focus_windows import DEFAULT, universe


def test_archived_targets_and_increment_are_complete_and_disjoint(tmp_path):
    plans = review.targets(review.records())
    days = pd.DatetimeIndex(plans["v6_high"])
    assert len(plans) == 10 and len(days) == 16
    assert days[0] == pd.Timestamp(FIRST) and days[-1] == pd.Timestamp("2026-09-30")
    assert all(len(plan) == 16 and all(len(w) == 30 for w in plan.values()) for plan in plans.values())
    names, extra = review.inventory(plans)
    assert len(names) == 328 and len(extra) == 145 and set(extra).isdisjoint(universe(DEFAULT))
    assert set(names) == set(extra) | set(universe(DEFAULT))
    path = tmp_path/"local"/"extra89.csv"
    review.write_plan(path, extra)
    assert list(universe(path)) == extra
    with pytest.raises(FileExistsError):
        review.write_plan(path, extra)
    rows = review.published(DEFAULT.with_name("ml_selection_trades.csv"), days)
    assert len(rows) == 150 and max(k[2] for k in rows) == days[-1]


def test_targets_reject_changed_inputs_dates_and_disagreement(tmp_path):
    (tmp_path/"ml_selection_picks.csv").write_text("changed\n")
    with pytest.raises(ValueError, match="archived"):
        review.records(tmp_path)
    f = review.records()
    with pytest.raises(ValueError, match="family"):
        review.targets(f, pd.DatetimeIndex(sorted(f.signal_date.unique()))+pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="repeated"):
        review.targets(pd.concat([f, f.iloc[:1]]))
    with pytest.raises(ValueError, match="Missing"):
        review.targets(f.iloc[1:])
    f.loc[0, "picks"] += "|"+f.loc[0, "picks"].split("|")[0]
    with pytest.raises(ValueError, match="differ"):
        review.targets(f)


def test_pr89_experiments_are_separate_replays_and_match_profiles():
    cfg = {case.key: case for case in review.experiments()}
    assert len(cfg) == 30 and all(case.capital == 1_000_000 and not case.equal for case in cfg.values())
    for k in review.MODELS:
        assert [cfg[k, s].costs for s in ("standard", "double", "thin")] == [1., 2., 1.]
        assert [cfg[k, s].participation for s in ("standard", "double", "thin")] == [.05, .05, .01]
    rng = np.random.default_rng(91)
    ix = pd.bdate_range("2023-01-03", periods=100)
    paths = {}
    for model, scenario in cfg:
        drift = (.001 if model.endswith("_high") else -.001) + (0. if scenario == "standard" else .05)
        paths[model, scenario] = pd.DataFrame({"ret": rng.normal(drift, .005, size=len(ix))}, index=ix)
    out = review.compare(paths, draws=79)
    assert len(out) == 8 and set(out.model) == set(review.ML)
    for r in out.itertuples():
        assert r.control == "v6_"+r.model.split("_")[-1]
        assert r.net == pytest.approx((1.+paths[r.model, "standard"].ret).prod()-1.)
        assert r.sim_lo < r.annual_relative < r.sim_hi and 0 < r.adjusted_p <= 1.
    k = ("v6_high", "standard")
    paths[k] = paths[k].iloc[1:]
    with pytest.raises(ValueError, match="clock"):
        review.compare(paths, draws=79)
    del paths[k]
    with pytest.raises(ValueError, match="Missing"):
        review.compare(paths, draws=79)


def test_thirty_cash_books_respect_their_own_cost_and_minute_budget(tmp_path):
    dates = pd.bdate_range(end=FIRST, periods=26).append(pd.DatetimeIndex(["2023-01-03", "2023-01-04", LAST]))
    symbols = pd.Index(["SH600000", "SZ002130"])
    x = np.ones((len(dates), len(symbols)))
    m = SimpleNamespace(dates=dates, symbols=symbols, close=x*10., factor=x, amount=x*1.e9,
                        p1000=x*10., p1010=x*10., st=np.zeros_like(x, dtype=int))
    shape = (3, 2, len(CELLS))
    store = SimpleNamespace(start=26, fen=np.full(shape, 1000), amounts=np.full(shape, 25000))
    basic = tmp_path/"stocks.parquet"
    pd.DataFrame(dict(stock_code=symbols.str[2:], out_date=[None, None])).to_parquet(basic)
    plan = {dates[25]: pd.Series({symbols[0]: 1.}), dates[26]: pd.Series({symbols[1]: 1.})}
    paths, trades, audit = review.replay(m, store, {k: plan for k in review.MODELS}, basic,
                                         experiments=review.experiments())
    assert len(paths) == len(audit) == 30 and audit.min_cash.min() >= 0
    for model in review.MODELS:
        assert [row[3] for row in trades[model, "standard"]] == [12000, -12000, 12000]
        assert trades[model, "thin"][0][3] == 2000
        assert paths[model, "double"].fee.sum() == pytest.approx(2.*paths[model, "standard"].fee.sum())
        assert paths[model, "thin"].exposure.iloc[-1] < paths[model, "standard"].exposure.iloc[-1]


def test_cost_reconciliation_uses_only_complete_quarters_and_excludes_boundary_day(monkeypatch):
    days = pd.period_range(FIRST, LAST, freq="M").to_timestamp(how="end").normalize()
    days = pd.DatetimeIndex([pd.Timestamp(FIRST), *days[1:]])
    q = ends(days)[::3]
    px = np.arange(100., 100.+len(days))[:, None]
    amount = np.ones_like(px)
    amount[3] = np.nan  # First quarter's last day, next signal day.
    m = SimpleNamespace(dates=days, symbols=pd.Index(["SH600000"]), close=px,
                        factor=np.ones_like(px), amount=amount)
    plan = {t: pd.Series({"SH600000": 1.}) for t in q}
    r = pd.Series(.01, index=days[1:])
    r.loc[r.index > q[-1]] = .40
    paths = {("test", "standard"): SimpleNamespace(ret=r)}
    published = {("test", a, b): (.02, .00075 if a == q[0] else 0.)
                 for a, b in zip(q[:-1], q[1:], strict=True)}
    monkeypatch.setattr(review, "published", lambda path, dates: published)
    quarters, result = review.reconcile(m, {"test": plan}, paths, None)
    assert len(quarters) == 15 and quarters.inactive_days.sum() == quarters.inactive_days.iloc[0] == 1
    assert quarters.close_net.iloc[0] == pytest.approx(1.03*.99925-1.)
    assert np.allclose(quarters.cash_net, 1.01**3-1.)
    assert result.cash_net.iloc[0] == pytest.approx(1.01**45-1.)
    assert result.close_net.iloc[0] == pytest.approx(1.45*.99925-1.)
    assert result.published_net.iloc[0] == pytest.approx(1.02**15-1.)
    assert np.allclose(result.cash_net-result.published_net, result.execution_gap+result.close_gap)
    published["test", q[0], q[1]] = (.02, 0.)
    with pytest.raises(ValueError, match="cost"):
        review.reconcile(m, {"test": plan}, paths, None)


def test_missing_amount_is_only_a_diagnostic_proxy_for_the_null_growth_floor():
    with duckdb.connect(config={"threads": 1}) as db:
        floor = db.execute("select greatest(1+NULL/100.0, 0.000001)").fetchone()[0]
    assert floor == pytest.approx(1.e-6)
    ratios = np.array([1., 1.8])
    observed = review.missing_amount_proxy(ratios, np.array([.5, .5]),
                                           np.array([[123., 0.], [100., np.nan]]), .002)
    assert observed["inactive_names"] == 1 and observed["inactive_days"] == 2
    assert observed["null_proxy_net"] == pytest.approx((.5+.9*floor**2)*.998-1.)
    np.testing.assert_array_equal(ratios, [1., 1.8])
