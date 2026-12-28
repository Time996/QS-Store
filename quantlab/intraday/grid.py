"""Preserve observations and gaps. Do not interpolate prices, volume or turnover."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import END, START

CLOCK = np.r_[np.arange(570, 691), np.arange(781, 901)].astype(np.int16)
SLOTS = len(CLOCK)
COLUMNS = "symbol date minute open high low close shares value_fen flags".split()
BREADTH = ("quotes", "active", "vs_open_n", "up", "down", "shares", "clean_yuan", "clean_n")
NDAYS = (END - START).days + 1


def _breaks(x):
    return np.flatnonzero((pc.not_equal(x["symbol"][:-1], x["symbol"][1:]).to_numpy(zero_copy_only=False))
                          | (pc.not_equal(x["date"][:-1], x["date"][1:]).to_numpy(zero_copy_only=False))) + 1


def batches(path, size=480_000):
    """Yield whole sessions for sorted minute shards. No records beyond the frozen window."""
    carry = None
    previous = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=size, columns=COLUMNS, use_threads=False):
        t = pa.Table.from_batches([batch])
        if any(t[c].null_count for c in COLUMNS if c != "value_fen"):
            raise ValueError("Null field outside value_fen")
        t = t.filter(pc.and_(pc.greater_equal(t["date"], START), pc.less_equal(t["date"], END)))
        if len(t) == 0:
            continue
        if carry is not None:
            t = pa.concat_tables([carry, t])
        change = _breaks(t)
        stop = change[-1] if len(change) else 0
        carry = t.slice(stop)
        if len(carry) > SLOTS:
            raise ValueError("Overfull or duplicated session")
        if stop:
            t = t.slice(0, stop)
            if previous is not None and previous >= (t["symbol"][0].as_py(), t["date"][0].as_py()):
                raise ValueError("Unsorted or duplicate key")
            previous = (t["symbol"][-1].as_py(), t["date"][-1].as_py())
            yield t
    if carry is not None:
        if previous is not None and previous >= (carry["symbol"][0].as_py(), carry["date"][0].as_py()):
            raise ValueError("Unsorted or duplicate key")
        yield carry


def layout(t):
    start = np.r_[0, _breaks(t)]
    names = t["symbol"].take(start)
    dates = t["date"].take(start)
    keys = list(zip(names.to_pylist(), dates.to_pylist()))
    if any(a >= b for a, b in zip(keys, keys[1:])):
        raise ValueError("Unsorted or duplicate stock day")
    minutes = t["minute"].to_numpy()
    slots = np.searchsorted(CLOCK, minutes)
    if np.any(slots >= SLOTS) or not np.array_equal(minutes, CLOCK[slots]):
        raise ValueError("Outside exchange clock")
    n = np.diff(np.r_[start, len(t)])
    index = slots + np.repeat(np.arange(len(n)) * SLOTS, n)
    if np.any(np.diff(index) <= 0):
        raise ValueError("Duplicate or unsorted minute")
    return names, dates, n, index


def compact(t, market=None):
    """A 09:30 observation, then 48 exact closes in fen; a zero sentinel means unavailable.

    Daily aggregates are diagnostics available AFTER the close. Each market cell only
    sees records up to that cell, even on truncated or internally incomplete days.
    """
    names, dates, counts, index = layout(t)
    shape = (len(counts), SLOTS)

    def dense(key, absent=0):
        a = t[key]
        values = pc.fill_null(a, absent).to_numpy() if a.null_count else a.to_numpy()
        result = np.full(shape, absent, dtype=values.dtype)
        result.ravel()[index] = values
        return result

    close, op, low, high = map(dense, ["close", "open", "low", "high"])
    shares, flags, value = dense("shares"), dense("flags"), dense("value_fen", -1)
    if np.any(shares < 0):
        raise ValueError("Negative volume")
    valid = (low > 0) & (low <= close) & (close <= high) & (op >= low) & (op <= high)
    active = valid & (shares > 0) & ((flags & 1) == 0)
    clean = active & (value > 0) & ((flags & 55) == 0)
    if market is not None:
        ids = (dates.to_numpy() - np.datetime64(START)).astype(int)
        paired = active & active[:, :1]
        fields = (valid, active, paired, paired & (close > close[:, :1]), paired & (close < close[:, :1]),
                  np.where(active, shares, 0), np.where(clean, value // 100, 0), clean)
        for key, data in zip(BREADTH, fields, strict=True):
            np.add.at(market[key], ids, data)
    # Stale prices are identifiable separately from absent observations.
    sampled = np.where(valid[:, ::5], close[:, ::5], 0)
    delta = np.diff(sampled, prepend=np.int32(0), axis=1)
    changes = np.diff(np.log(close.clip(min=1).astype(float)), axis=1)
    changes[~(valid[:, :-1] & valid[:, 1:])] = 0
    squares = changes**2
    mask = (np.uint64(1) << np.arange(49, dtype=np.uint64))
    v = shares.sum(axis=1)
    hl = np.where(valid, low, np.iinfo(low.dtype).max).min(axis=1)
    def ratio(a):
        return np.rint(a * 10000.0 / np.maximum(1, v)).astype(np.uint16)
    return pa.table({
        "symbol": names, "date": dates,
        "observations": counts.astype("uint8"),
        "usable": valid.sum(axis=1).astype("uint8"),
        "active": active.sum(axis=1).astype("uint8"),
        "missing_value": (active & (value <= 0)).sum(axis=1).astype("uint8"),
        "reliable": clean.sum(axis=1).astype("uint8"),
        "flags": np.bitwise_or.reduce(flags, axis=1),
        "daily_shares": v,
        "known_yuan": (np.maximum(value, 0).sum(axis=1) // 100),
        "open_fen": op[:, 0], "high_fen": np.where(valid, high, 0).max(axis=1),
        "low_fen": np.where(valid.any(axis=1), hl, 0), "close_fen": sampled[:, -1],
        "early_bps": ratio(shares[:, :31].sum(axis=1)), "late_bps": ratio(shares[:, -30:].sum(axis=1)),
        "rv_bps": np.rint(10000 * np.sqrt(squares.sum(axis=1))).astype("int32"),
        "down_rv_bps": np.rint(10000 * np.sqrt(np.where(changes < 0, squares, 0).sum(axis=1))).astype("int32"),
        "traded_mask": (active[:, ::5] * mask).sum(axis=1),
        "delta_fen": pa.FixedSizeListArray.from_arrays(pa.array(delta.ravel()), 49),
    })


def decode(delta):
    return delta.combine_chunks().values.to_numpy().reshape(-1, 49).cumsum(axis=1)


def market_arrays():
    return {k: np.zeros((NDAYS, SLOTS), np.int64 if k in ("shares", "clean_yuan") else np.int32)
            for k in BREADTH}
