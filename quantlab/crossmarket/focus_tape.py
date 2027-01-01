"""Cross-check a small execution tape against the existing market cache."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..intraday import ROOT as MINUTES
from ..intraday.focus_windows import DEFAULT, FIRST, FOLDER, build, universe
from . import REPORT, ROOT
from .source import Market
from .windows import CELLS, axis, restore


def stocks(m, names):
    """Preserve the full calendar and only copy fields required by the ledger."""
    symbols = pd.Index(names)
    ids = m.symbols.get_indexer(symbols)
    if not len(ids) or (ids < 0).any() or not symbols.is_unique or not symbols.is_monotonic_increasing:
        raise ValueError("Unknown or unordered security")
    fields = ("close", "factor", "st", "amount", "usable", "p1000", "p1010", "p1030")
    return SimpleNamespace(symbols=symbols, dates=m.dates,
                           **{k: getattr(m, k)[:, ids] for k in fields})


def restore_tape(m, files):
    start = int(m.dates.searchsorted(pd.Timestamp(FIRST)))
    shape = axis(m, start)
    seen = np.zeros(shape[:2], dtype=bool)
    px = np.zeros(shape, dtype=np.int32)
    qty = np.zeros_like(px)
    for path in files:
        for b in pq.ParquetFile(path).iter_batches(use_threads=False):
            t = m.dates.get_indexer(pd.DatetimeIndex(b["date"].to_numpy(zero_copy_only=False)))
            j = m.symbols.get_indexer(b["symbol"].to_pylist())
            i = t-start
            if ((i < 0).any() or (j < 0).any() or seen[i, j].any()
                    or len(np.unique(i*shape[1]+j)) != len(i)):
                raise ValueError("Unknown or repeated stock day")
            values, _, safe = restore(b)
            for minute, known in ((610, m.p1010), (630, m.p1030)):
                ref = np.rint(np.nan_to_num(known[t, j].astype(float))*100)
                if not np.array_equal(values[:, CELLS.index(minute)], ref):
                    raise ValueError("Disagreement with five-minute archive")
            px[i, j], qty[i, j], seen[i, j] = values, safe, True
    if ((m.usable[start:] > 0) & ~seen).any():
        raise ValueError("Missing stock day in focus tape")
    rows = []
    for year in m.dates[start:].year.unique():
        mask = m.dates[start:].year == year
        coverage = seen[mask]
        active = (qty[mask, :, :10] > 0).sum(axis=2)
        rows.append(dict(year=year, days=int(mask.sum()), symbols=int(coverage.any(axis=0).sum()),
                         stock_days=int(coverage.sum()), no_volume=int(((active == 0) & coverage).sum()),
                         ten_active=int((active == 10).sum()), usable_minutes=int(active.sum())))
    return SimpleNamespace(start=start, fen=px, amounts=qty), pd.DataFrame(rows)


def load(m, folder=FOLDER, plan=DEFAULT, minutes=MINUTES):
    focus = stocks(m, universe(plan))
    files = build(minutes, plan, folder)
    store, summary = restore_tape(focus, files)
    return focus, store, summary


def run(root, folder, report, minutes):
    m = Market(root)
    m.verify()
    _, _, data = load(m, folder, minutes=minutes)
    report.mkdir(exist_ok=True, parents=True)
    data.to_csv(report / "focus_coverage.csv", index=False)
    print(data.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--minutes", type=Path, default=MINUTES)
    run(**vars(p.parse_args()))
