import numpy as np
import pandas as pd
import pytest

from quantlab.timing.closing_evaluation import next_targets, changes, compare


def test_orders_use_previous_session_even_across_missing_quote():
    dates = pd.bdate_range("2020-01-02", periods=8)
    x = pd.Series([.55, .54, .44, .45, .99, .45, .8], index=dates.delete(2))
    y = next_targets(x, dates)
    np.testing.assert_allclose(y, [np.nan, .8, .5, np.nan, .2, .2, .8, .2])
    with pytest.raises(ValueError):
        next_targets(x[::-1], dates)
    with pytest.raises(ValueError):
        next_targets(x+1, dates)


def test_no_repeat_after_hold_or_missing_observation():
    target = pd.Series([.8, .8, np.nan, .8, .5, .2, .2, .8])
    summary = changes(target, pd.Series(np.arange(1., 9.)))
    assert summary["distinct"] == 4 and summary["signals"] == 7
    assert summary["strong_calls"] == 2 and summary["weak_calls"] == 1
    assert summary["strong_hits"] == 1 and summary["weak_scored"] == 0


def test_paired_blocks_must_share_a_calendar():
    x = pd.Series(np.cos(np.arange(100))*.02)
    y = x.shift(1, fill_value=.02)
    matched = compare({("a", "one"): (x, y), ("a", "two"): (y, x)}, draws=40)
    assert matched.delta.sum() == pytest.approx(0)
    assert matched.sim_hi.iloc[0] == pytest.approx(-matched.sim_lo.iloc[1])
    with pytest.raises(ValueError):
        compare({("a", "one"): (x, y.iloc[1:])}, draws=40)
