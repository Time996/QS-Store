from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quantlab.intraday import focus_windows as fw
from quantlab.intraday.sources import digest


def test_only_original_code_column_enters_list(tmp_path):
    p = tmp_path / "plan.csv"
    p.write_text("picks,net\nsz.002130|sh.600000,ignored\nsh.600000,changed\n")
    assert fw.universe(p) == ("SH600000", "SZ002130")
    for bad in ("", "601111", "sz.60010", "sh.123456|", "bj.000123"):
        p.write_text("picks,net\n" + bad + ",0\n")
        with pytest.raises(ValueError):
            fw.universe(p)


def test_coverage_does_not_accept_duplicates_or_drop_rows():
    expected = [("SZ002130", date(2025, 2, d)) for d in (5, 6)]
    table = pa.table({"symbol": ["SZ002130"] * 2, "date": [day for _, day in expected]})
    fw.require_days(table.take([1, 0]), expected)
    for bad in (table.take([0]), table.take([0, 0])):
        with pytest.raises(ValueError, match="coverage"):
            fw.require_days(bad, expected)


def test_date_cut_and_symbol_filter():
    df = pa.table({"symbol": ["SH600000"] * 4 + ["SZ002130"],
                   "date": [date(2022, 12, 30), date(2023, 1, 3), fw.END,
                            date(2027, 1, 4), date(2023, 1, 3)]})
    assert fw.keys(fw.subset(df, ("SH600000",))) == [
        ("SH600000", date(2023, 1, 3)), ("SH600000", fw.END)]


def test_offline_default_and_replay_integrity(tmp_path, monkeypatch):
    def reject(*_):
        raise AssertionError("Network call")
    monkeypatch.setattr(fw, "fetch", reject)
    out = tmp_path / "output"
    out.mkdir()
    code = "SH600000"
    day = date(2024, 3, 11)
    cols = {k: [100, 102] for k in ["open", "low", "close", "high"]}
    t = pa.table(dict(symbol=[code] * 2, date=[day] * 2, minute=[606, 610],
                      shares=[500, 300], value_fen=[50000, 30600], flags=[0, 0], **cols))
    path = tmp_path / "test.parquet"
    pq.write_table(t, path)
    entry = dict(name=path.name, rows=2, sha256=digest(path), bytes=path.stat().st_size, days="sample")
    job = ("test", entry, [(code, day)])
    args = (job, (code,), out, tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError):
        fw.materialize(*args, False)
    with pytest.raises(ValueError, match="row mismatch"):
        fw.extract(path, (code,), 3)
    dest, count = fw.materialize(*args, True)
    assert count == 1 and fw.materialize(*args, False) == (dest, count)
    assert pq.read_table(dest)["q610"][0].as_py() == 300
    with pytest.raises(ValueError, match="changed"):
        fw.materialize(job, (code, "SZ002130"), out, None, None, False)
    dest.write_bytes(dest.read_bytes()+b"x")
    with pytest.raises(ValueError, match="changed"):
        fw.materialize(*args, False)
