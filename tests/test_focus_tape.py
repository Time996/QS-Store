from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quantlab.crossmarket.focus_tape import restore_tape, stocks
from quantlab.intraday.windows import CELLS


def fixtures(tmp_path):
    fields = ("close", "factor", "st", "amount", "usable", "p1000", "p1010", "p1030")
    m = SimpleNamespace(dates=pd.DatetimeIndex(["2022-12-30", "2023-01-03"]),
                        symbols=pd.Index(["SH600000", "SZ002130"]),
                        **{k: np.ones((2, 2)) for k in fields})
    table = {"symbol": ["SZ002130"], "date": [m.dates[1].date()]}
    for minute in CELLS:
        table[f"d{minute}"] = [100 if minute == 606 else 0]
        table[f"q{minute}"] = [500]
        table[f"f{minute}"] = [4 if minute == 610 else 0]
    path = tmp_path/"sample.parquet"
    pq.write_table(pa.table(table), path)
    return m, path


def test_focus_windows_keep_conservative_quantity_and_session_axis(tmp_path):
    m, path = fixtures(tmp_path)
    f = stocks(m, ["SZ002130"])
    tape, stats = restore_tape(f, [path])
    assert tape.start == 1 and tape.amounts.shape == (1, 1, len(CELLS))
    assert tape.amounts[0, 0, CELLS.index(610)] == 400
    assert stats.iloc[0].usable_minutes == 10
    assert stats.iloc[0].stock_days == 1
    with pytest.raises(ValueError, match="repeated"):
        restore_tape(f, [path, path])
    with pytest.raises(ValueError, match="Missing"):
        restore_tape(m, [path])
    f.p1010[1, 0] = 1.01
    with pytest.raises(ValueError, match="five-minute"):
        restore_tape(f, [path])


def test_focus_windows_reject_unmapped_or_repeated_ids(tmp_path):
    m, _ = fixtures(tmp_path)
    for bad in (["SZ123456"], ["SZ002130", "SZ002130"], list(m.symbols[::-1]), []):
        with pytest.raises(ValueError):
            stocks(m, bad)
