"""Synthetic US and Shanghai clocks, with no network dependency."""
import json

import numpy as np
import pandas as pd
import pytest

from quantlab.timing.overnight_closes import align, audit, observed_at, parse, fingerprint, load


def test_separate_dst_instants_exclude_same_us_date():
    dates = pd.DatetimeIndex(["2024-03-08", "2024-03-11", "2024-03-12"])
    assert observed_at(dates).tz_convert("Asia/Shanghai").hour.tolist() == [5, 4, 4]
    p = pd.DataFrame({"ETF": [100., 110., 11.]}, index=dates)
    cn = pd.bdate_range("2024-03-08", "2024-03-13")
    move, n = align(p, cn)
    assert n.iloc[:2].isna().all()
    assert n.iloc[2:].tolist() == [1, 1]
    assert move.iloc[2, 0] == pytest.approx(np.log(1.1))
    p.iloc[2] = 999
    pd.testing.assert_frame_equal(move.iloc[:-1], align(p, cn)[0].iloc[:-1])


def test_us_holiday_is_missing_and_china_break_compounds_once():
    d = pd.DatetimeIndex(["2024-07-03", "2024-07-05", "2024-07-08", "2024-07-09"])
    p = pd.DataFrame({"A": [10, 12, 14, 18]}, index=d)
    cn = pd.DatetimeIndex(["2024-07-04", "2024-07-05", "2024-07-10"])
    r, n = align(p, cn)
    assert n.iloc[1:].tolist() == [0, 3]
    assert r.iloc[:2, 0].isna().all()
    assert r.iloc[-1, 0] == pytest.approx(np.log(1.8))
    a = audit(p, cn).iloc[0]
    assert (a.complete, a.no_close, a.us_sessions) == (1, 1, 3)


def test_nasdaq_rows_and_aggregate_contract(tmp_path):
    data = dict(symbol="A", totalRecords=2,
                tradesTable=dict(rows=[dict(date="03/11/2024", close="$1,012.50"),
                                       dict(date="03/08/2024", close="1000")]))
    raw = json.dumps(dict(data=data))
    p = parse(raw, "A")
    assert p.tolist() == [1000., 1012.5]
    with pytest.raises(ValueError):
        parse(raw, "B")
    for old, new in [("03/11", "03/08"), ("03/11", "03/09"), ("1000", "nan"), ("1000", "0"),
                     ("2024", "2027"), ('"totalRecords": 2', '"totalRecords": 5')]:
        with pytest.raises(ValueError):
            parse(raw.replace(old, new), "A")
    x = pd.DataFrame({"A": p, "B": 2*p})
    assert fingerprint(x) == fingerprint(x[["B", "A"]])
    assert fingerprint(x) != fingerprint(x * 1.000001)
    with pytest.raises(FileNotFoundError):
        load(tmp_path)


def test_bad_dates_and_missing_prices_stop():
    x = pd.DataFrame({"x": [100., 101.]}, index=pd.bdate_range("2024-01-10", periods=2))
    for prices in (x.iloc[::-1], x * np.nan, x * -1., x.set_axis(pd.bdate_range("2026-12-21", periods=2))):
        with pytest.raises(ValueError):
            align(prices, x.index)
    with pytest.raises(ValueError):
        align(x, x.index + pd.Timedelta(hours=15))
