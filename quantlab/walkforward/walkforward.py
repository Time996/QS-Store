"""Purged/embargo expanding walk-forward splits for monthly signal dates.

Not a performance backtest; supplies train/test indices so an alpha or risk model
cannot fit on test-period labels. `embargo` drops the last N training dates before test.
"""
from __future__ import annotations


def expanding_walkforward_splits(dates, n_splits: int = 5, min_train: int = 24, embargo: int = 1) -> list[dict]:
    ds = [str(x) for x in dates]
    # preserve order and uniqueness
    ds = list(dict.fromkeys(ds)); n = len(ds)
    if n < min_train + n_splits: raise ValueError("not enough dates for requested walk-forward")
    test_size = max(1, (n - min_train) // n_splits)
    out = []
    first_test = n - n_splits * test_size
    for k in range(n_splits):
        ts = first_test + k * test_size
        te = min(n, ts + test_size if k < n_splits - 1 else n)
        tr_end = ts - embargo
        if tr_end < min_train: continue
        out.append({"fold": len(out), "train_dates": ds[:tr_end], "test_dates": ds[ts:te], "embargo": embargo})
    return out
