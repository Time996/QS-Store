from calendar import monthrange
from datetime import date, datetime, timedelta
import json

import pytest

from quantlab.timing.closing_snapshot import (CORE, URLS, LOCAL, check_clock, eligible, exchange_clock,
                                              inspect, month_sessions, summary)

DAY = date(2026, 12, 30)


def records(folder, *, volume="10004", value="100040.12", price="10.00", inactive="00",
            stamp="20261230151500", header="Wed, 30 Dec 2026 09:00:00 GMT", duplicate=False):
    code = CORE[0]
    qq = [""]*37
    qq[1:7] = ["测试", code, "10.00", "9.50", "9.90", "100"]
    qq[30] = stamp
    qq[33:] = ["10.30", "9.70", "10.00/100/100040", "100"]
    sn = [""]*33
    sn[:6] = ["测试", "9.90", "9.50", price, "10.30", "9.70"]
    sn[8:10] = [volume, value]
    sn[30:] = ["2026-12-30", "15:45:12", inactive]
    for k, data in [("qq", 'v_sz'+code+'="'+'~'.join(qq)+'";'),
                    ("sn", 'var hq_str_sz'+code+'="'+','.join(sn)+'";')]:
        obj = dict(payload=data+"\n"+data if duplicate else data, url=URLS[k],
                   time="2026-12-30T17:00:04+08:00", date=header)
        (folder/(k+".json")).write_text(json.dumps(obj), encoding="utf8")


def test_partial_quotes_do_not_fill_others(tmp_path):
    records(tmp_path)
    f = inspect(tmp_path, DAY)
    assert len(f["rejected"]) == 5
    assert summary(f)["verified"] == 1
    assert f["closes"][CORE[0]]["shares"] == 10004
    assert summary(f)["max_difference_yuan"] == pytest.approx(.12)


@pytest.mark.parametrize("bad", [dict(volume="10051"), dict(value="100040.51"), dict(price="10.01"),
                                 dict(inactive="01"), dict(stamp="20261229153000"),
                                 dict(stamp="20261230143100"), dict(stamp="20261230175400")])
def test_out_of_date_or_inconsistent_rejected(tmp_path, bad):
    records(tmp_path, **bad)
    assert summary(inspect(tmp_path, DAY))["verified"] == 0


def test_duplicated_bad_time_and_reservation(tmp_path):
    for arg in (dict(duplicate=True), dict(header="Wed, 30 Dec 2026 07:00:00 GMT")):
        records(tmp_path, **arg)
        with pytest.raises(ValueError):
            inspect(tmp_path, DAY)
    for bad in (date(2026, 12, 21), date(2026, 12, 25), date(2026, 12, 26)):
        with pytest.raises(ValueError):
            eligible(bad)
    for now in (datetime(2026, 12, 30, 15, 59, tzinfo=LOCAL), datetime(2026, 12, 30, 20)):
        with pytest.raises(ValueError):
            check_clock(now)


def month(y, m):
    days = [date(y, m, 1)+timedelta(days=i) for i in range(monthrange(y, m)[1])]
    return json.dumps(dict(data=[dict(jyrq=str(d), jybz=str(int(d.weekday()<5 and d != date(2027, 1, 1))))
                                 for d in days]))


def test_exchange_calendar_excludes_holiday_and_missing_rows(tmp_path):
    with pytest.raises(ValueError):
        month_sessions('{"data":[]}', "2027-01")
    (tmp_path/"2026-12.json").write_text(month(2026, 12))
    with pytest.raises(ValueError):
        exchange_clock(tmp_path, DAY)
    (tmp_path/"2027-01.json").write_text(month(2027, 1))
    dates, checks = exchange_clock(tmp_path, DAY)
    assert dates[0] == date(2026, 12, 2) and dates[20] == DAY and dates[-1] == date(2027, 1, 8)
    assert len(checks) == 2
