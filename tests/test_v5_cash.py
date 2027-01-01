import numpy as np
import pandas as pd
import pytest

from quantlab.crossmarket.v5_cash import cases, decisions, directions
from quantlab.crossmarket.v5_replay import reference


def test_decisions_follow_the_next_trading_session_and_preserve_the_roster():
    dates = pd.DatetimeIndex(["2024-09-30", "2024-10-08", "2024-10-09"])
    ids = pd.Index(["a", "b"])
    w = pd.Series({"b": .8, "a": .2})
    assert decisions(dates, ids, {dates[0]: w}) == {1: {1: .8, 0: .2}}
    assert decisions(dates, ids, {dates[0]: w}, equal=True) == {1: {1: .5, 0: .5}}
    for key in (pd.Timestamp("2024-10-01"), dates[-1]):
        with pytest.raises(ValueError):
            decisions(dates, ids, {key: w})
    with pytest.raises(ValueError):
        decisions(dates, ids, {dates[0]: w * 1.2})
    assert len(list(cases({"quarterly_high": {}, "monthly_high": {}}))) == 6


def test_buy_and_reduction_outcomes_use_only_actual_fills():
    curve = pd.DataFrame(dict(buys=[2, 0, 0, 1], sells=[0, 1, 1, 0],
                              blocked_buy=[1, 0, 0, 0], blocked_sell=[0, 0, 0, 0]))
    trades = [(0, 0, 300, 100), (0, 1, 100, 100), (1, 0, -100, -100),
              (2, 1, -100, -100), (3, 0, 100, 100)]
    px = np.array([[1., 2.], [2., 2.], [1., np.nan], [1., 2.]])
    buy, sell = directions(curve, trades, px, 1)
    assert buy["submitted"] == 4 and buy["filled"] == 3 and buy["censored"] == 1
    assert buy["flat"] == 1 and buy["hit"] == .5 and buy["day_coverage"] == .5
    assert sell["submitted"] == 2 and sell["unpriced"] == 1 and sell["hit"] == 1.
    with pytest.raises(ValueError, match="parent"):
        list(directions(curve, trades+[trades[0]], px, 1))
    with pytest.raises(ValueError, match="count"):
        list(directions(curve, trades[1:], px, 1))


def test_same_exposure_is_a_constant_posthoc_reference():
    r = pd.Series([.2, -.1, .05])
    e = pd.Series([.8, .3, .4])
    np.testing.assert_allclose(reference(r, e), r*.5)
    with pytest.raises(ValueError):
        reference(r, e.iloc[::-1])
    with pytest.raises(ValueError):
        reference(r, e*2)


def test_replay_waits_for_sale_and_reconciles_cash(tmp_path):
    from types import SimpleNamespace
    from quantlab.crossmarket.v5_cash import replay
    from quantlab.crossmarket.windows import CELLS

    dates = pd.bdate_range(end="2022-12-30", periods=26).append(
        pd.DatetimeIndex(["2023-01-03", "2023-01-04", "2023-01-05", "2026-11-30"]))
    symbols = pd.Index(["SH600000", "SZ002130"])
    x = np.ones((len(dates), 2))
    m = SimpleNamespace(dates=dates, symbols=symbols, factor=x, amount=x*1.e9, close=x*10,
                        st=np.zeros_like(x, dtype=int), p1000=x*10, p1010=x*10)
    shape = (4, 2, len(CELLS))
    store = SimpleNamespace(start=26, fen=np.full(shape, 1000), amounts=np.full(shape, 5_000_000))
    store.fen[1, 0] = 900  # Lower lock blocks the exit.
    store.fen[1, 1] = 1100  # Upper lock blocks the replacement purchase.
    basic = tmp_path/"basic.parquet"
    pd.DataFrame(dict(stock_code=["600000", "002130"], out_date=[None, None])).to_parquet(basic)
    w = {dates[25]: pd.Series({symbols[0]: 1.}), dates[26]: pd.Series({symbols[1]: 1.})}
    paths, trades, audit = replay(m, store, {"monthly_high": w}, basic)
    f = paths[("monthly_high", "standard")]
    done = trades[("monthly_high", "standard")]
    assert [r[0] for r in done] == [26, 28]
    assert done[0][3] == -done[1][3] > 0
    assert f.blocked_sell.sum() == f.blocked_buy.sum() == 1
    assert f.pending.tolist() == [0, 1, 0, 0]
    assert f.cash.min() >= 0 and f.holdings.iloc[-1] == 0
    assert audit.iloc[0].fees == pytest.approx(f.fee.sum())
    assert f.nav.iloc[-1]*1.e6 == pytest.approx(1.e6-f.fee.sum())
