from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from quantlab.timing import closing_model as clf
from quantlab.timing import prospective
from quantlab.timing.closing_snapshot import LOCAL


def sample():
    rng = np.random.default_rng(222)
    ids = pd.bdate_range("2016-01-01", "2020-12-31")
    c = 13*np.exp(rng.normal(0., .012, len(ids)).cumsum())
    return pd.DataFrame(dict(close=c, open=c*.998, high=c*1.012, low=c*.99, factor=1.,
                             amount=rng.uniform(5.e7, 1.e8, len(c)), is_st=False,
                             px606=c*rng.uniform(.99, 1.01, len(c))), index=ids)


def test_reconstructed_close_and_disconnected_history_are_identical():
    d = sample()
    x, _ = clf.examples(d, "joint")
    live = d.iloc[-1].to_dict()
    live["previous"] = d.close.iloc[-2]
    y = clf.point(d.iloc[:-17], live, d.index[-21], d.index[-1], "joint")
    np.testing.assert_allclose(y.to_numpy(), x.tail(1).to_numpy())
    d.iloc[-20:-2] = d.iloc[-20:-2].assign(close=10000., high=10000., amount=99.)
    z, _ = clf.examples(d, "joint")
    pd.testing.assert_frame_equal(z.tail(1), x.tail(1))
    with pytest.raises(ValueError):
        clf.point(d.iloc[:-17], live, d.index[-12], d.index[-1], "joint")


def test_outcomes_are_not_filled_across_missing_prices():
    d = sample()
    i = 580
    d.iloc[i+6, d.columns.get_loc("px606")] = np.nan
    y = clf.response(d)
    assert y.mature.iloc[i] == d.index[i+6] and np.isnan(y.y.iloc[i])
    assert y.y.tail(6).isna().all()
    k = i-1
    assert y.y.iloc[k] == float(d.px606.iloc[k+6] > d.px606.iloc[k+1])


def test_future_changes_do_not_change_the_fit():
    d = sample()
    a = clf.fit({"one": clf.examples(d, "joint")}, 2020)
    d.loc["2020":, ["close", "px606", "amount"]] = 42.
    b = clf.fit({"one": clf.examples(d, "joint")}, 2020)
    assert a.last_outcome.year == 2019 and a.counts == b.counts
    np.testing.assert_array_equal(a.beta, b.beta)
    x, _ = clf.examples(d, "joint")
    with pytest.raises(ValueError):
        a.score(x.iloc[:50])
    with pytest.raises(ValueError):
        a.score(x.iloc[-50:, ::-1])
    with pytest.raises(ValueError):
        clf.fit({"one": clf.examples(d.iloc[:20], "joint")}, 2020)


def test_same_schedule_and_missing_observation():
    d = sample()
    d.iloc[-12, d.columns.get_loc("is_st")] = True
    masks = [clf.examples(d, name)[0].notna().all(axis=1) for name in clf.VARIANTS]
    assert all(m.equals(masks[0]) for m in masks)
    assert not masks[0].iloc[-12] and masks[0].iloc[-1]
    assert [clf.decision(p) for p in (.45, .5, .55)] == ["weak", "neutral", "strong"]
    with pytest.raises(ValueError):
        clf.decision(np.nan)


def test_before_auction_only_no_backfill():
    days = list(pd.bdate_range(end="2026-12-30", periods=21).date)
    days += [date(2026, 12, 31)] + list(pd.bdate_range("2027-01-04", periods=5).date)
    record = {"fetched_at": "2026-12-30T19:30:00+08:00", "day": "2026-12-30"}
    auction = datetime(2026, 12, 31, 9, 15, tzinfo=LOCAL)
    prospective.clock(record, days, auction-timedelta(microseconds=1))
    for stamp in (auction, auction+timedelta(days=1), auction-timedelta(days=1), datetime(2026, 12, 30)):
        with pytest.raises(ValueError):
            prospective.clock(record, days, stamp)
    with pytest.raises(ValueError):
        prospective.clock(record, days[::-1], auction-timedelta(seconds=1))


def test_protected_existing_log(tmp_path):
    prospective.private_log(tmp_path).write_text("protected")
    with pytest.raises(FileExistsError):
        prospective.issue(None, tmp_path)
    assert prospective.private_log(tmp_path).read_text() == "protected"
