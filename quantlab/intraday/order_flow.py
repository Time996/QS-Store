"""Three-second A-share book observations and signals with separate forward labels."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..public_sample import TRADES
from . import CORE, END, ROOT, START
from .depth import DEPTH_REV, DEST
from .prints import COLUMNS, OUTPUT, SYMBOL, TICKER, rebuild
from .sources import digest

SESSIONS = ((34200, 41400), (46800, 53820))
HISTORY = (30, 60, 300)
HORIZONS = ((3, 30), (3, 60), (3, 300), (12, 60), (30, 60))
LEVELS = 10
STEP = 3
RESULT = ROOT.parent / "flow"
WINDOWS = (1, 3, 5, 10)


def contribution(bid, ask, bq, aq):
    """Bid additions minus ask additions at each occupied rank, in shares."""
    bid, ask, bq, aq = [np.asarray(a, dtype=float) for a in (bid, ask, bq, aq)]
    if not (bid.shape == ask.shape == bq.shape == aq.shape) or bid.ndim not in (1, 2):
        raise ValueError("Price and queue arrays must agree")
    ok = (bid > 0) & (ask > bid) & (bq > 0) & (aq > 0) & np.isfinite(bid + ask + bq + aq)
    changes = ((bid[1:] >= bid[:-1]) * bq[1:] - (bid[1:] <= bid[:-1]) * bq[:-1]
               - (ask[1:] <= ask[:-1]) * aq[1:] + (ask[1:] >= ask[:-1]) * aq[:-1])
    out = np.full_like(bid, np.nan)
    out[1:] = np.where(ok[1:] & ok[:-1], changes, np.nan)
    return out


def book_grid(frame, start, stop):
    """A gap or a repeated stamp breaks the event chain. Never carry across lunch."""
    if (start, stop) not in SESSIONS or frame.ticker.nunique() != 1:
        raise ValueError("Expected one ticker and a continuous session")
    rows = frame.loc[frame.time_ms.between(start * 1000, stop * 1000, inclusive="left")]
    if not (rows.time_ms % (STEP * 1000) == 0).all():
        raise ValueError("Off-grid timestamp")
    seconds = np.arange(start, stop, STEP)
    grid = rows.drop_duplicates("time_ms", keep=False).set_index("time_ms").reindex(seconds * 1000)

    def extract(field, suffix=""):
        return grid[[f"{field}_{i}{suffix}" for i in range(1, LEVELS + 1)]].to_numpy(dtype=float)
    bid = extract("bid_price", "_x10000")
    ask = extract("ask_price", "_x10000")
    bq, aq = extract("bid_volume"), extract("ask_volume")
    ok = (bid > 0) & (ask > bid) & (bq > 0) & (aq > 0) & np.isfinite(bid + ask + bq + aq)
    ok[:, 1:] &= (np.diff(bid, axis=1) < 0) & (np.diff(ask, axis=1) > 0)
    ok = np.logical_and.accumulate(ok, axis=1)
    return seconds, *(np.where(ok, a, np.nan) for a in (bid, ask, bq, aq))


def rolling(values, seconds):
    """Closed on the right and strict about missing data."""
    return pd.DataFrame(values).rolling(seconds // STEP).sum().to_numpy()


def lag(x, n):
    y = np.full_like(x, np.nan, dtype=float)
    if n > 0:
        y[n:] = x[:-n]
    elif n < 0:
        y[:n] = x[-n:]
    else:
        y[:] = x
    return y


def quote_features(book):
    seconds, bid, ask, bq, aq = book
    mid = .5 * (bid[:, 0] + ask[:, 0])
    out = {"time_s": seconds, "spread": 10000 * (ask[:, 0] - bid[:, 0]) / mid}
    for k in WINDOWS:
        b = bq[:, :k].sum(axis=1)
        a = aq[:, :k].sum(axis=1)
        out[f"obi{k}"] = (b - a) / (b + a)
    events = contribution(bid, ask, bq, aq)
    for h in HISTORY:
        out[f"past{h}"] = 10000 * (mid / lag(mid, h // STEP) - 1)
        depth = rolling(.5 * (bq + aq), h) / (h // STEP)
        normalized = rolling(events, h) / depth
        for k in range(LEVELS):
            out[f"ofi{h}_{k+1}"] = normalized[:, k]
    return pd.DataFrame(out)


def tape_windows(trades, starts, length):
    """Trade windows [start, end) in integer seconds. 'B' is the feed's own mark."""
    t = trades.time_s.to_numpy()
    if np.any(t[1:] < t[:-1]) or not trades.side.isin(["B", "S"]).all():
        raise ValueError("Unordered trades or unknown side")
    v = trades.volume.to_numpy(dtype=np.int64)
    px = trades.price_x10000.to_numpy(dtype=np.int64)
    left, right = np.searchsorted(t, starts), np.searchsorted(t, starts + length)

    def total(x):
        cumulative = np.r_[0, x.cumsum()]
        return cumulative[right] - cumulative[left]
    shares = total(v)
    divisor = np.where(shares > 0, shares, np.nan)
    signed = total(np.where(trades.side.eq("B"), v, -v))
    return signed / divisor, total(px * v) / divisor, shares


def forward_labels(book, trades=None):
    """Hypothetical 100-share quotes and realized market VWAPs. No fills assumed."""
    seconds, bid, ask, bq, aq = book
    mid = .5 * (bid[:, 0] + ask[:, 0])
    displayed = (bq[:, 0] >= 100) & (aq[:, 0] >= 100)
    out = {}
    for delay, horizon in HORIZONS:
        suffix = f"_{delay}_{horizon}"
        first, last = -delay // STEP, -(delay + horizon) // STEP
        mark = lag(mid, first)
        out["future" + suffix] = 10000 * (lag(mid, last) - mark) / mark
        enough = (lag(displayed, first) == 1) & (lag(displayed, last) == 1)
        for name, quotes, sign in (("buy", ask[:, 0], 1), ("sell", bid[:, 0], -1)):
            diff = sign * 10000 * (lag(quotes, last) - lag(quotes, first)) / mark
            out[name + suffix] = np.where(enough, diff, np.nan)
        if trades is not None:
            early, late = seconds + delay, seconds + delay + horizon
            _, x, vx = tape_windows(trades, early, 15)
            _, y, vy = tape_windows(trades, late, 15)
            liquid = (vx >= 2000) & (vy >= 2000) & (late + 15 <= seconds[-1] + STEP)
            out["vwap" + suffix] = np.where(liquid, 10000 * (y - x) / mark, np.nan)
    return pd.DataFrame(out)


def sample(frame, trades, day):
    if not START <= day <= END:
        raise ValueError("Date outside research range")
    rows = []
    for start, stop in SESSIONS:
        book = book_grid(frame, start, stop)
        seconds = book[0]
        features = quote_features(book)
        if trades is not None:
            if not trades.ticker.eq(frame.ticker.iloc[0]).all():
                raise ValueError("Trade and book tickers differ")
            for h in HISTORY:
                side, _, _ = tape_windows(trades, seconds - h, h)
                features[f"signed{h}"] = np.where(seconds - h >= start, side, np.nan)
        observed = (seconds % 30 == 0) & (seconds >= start + max(HISTORY)) & (seconds + 3 < stop)
        xy = pd.concat([features, forward_labels(book, trades)], axis=1)
        rows.append(xy.loc[observed].assign(date=day, ticker=frame.ticker.iloc[0]))
    return pd.concat(rows, ignore_index=True)


def panel(root, ticks, receipt):
    info = json.loads((root / "depth.json").read_text(encoding="utf8"))
    records = json.loads(receipt.read_text(encoding="utf8"))
    policy = info["policy"]
    if (policy["revision"] != DEPTH_REV or policy["cutoff"] != END.isoformat()
            or policy["planned"] != len(info["parts"]) or sorted(CORE) != policy["core"]
            or records["cutoff"] != END.isoformat() or records["symbol"] != SYMBOL
            or records["extract_revision"] != TRADES.rsplit("/", 1)[1]):
        raise ValueError("Unrecognized input version or incomplete depth")
    for key, entry in sorted(info["parts"].items()):
        if not entry["detail"]:
            continue
        day, prefix = key.split("_")
        stamp = date.fromisoformat(day)
        if not START <= stamp <= END:
            raise ValueError("Out-of-range depth partition")
        path = root / "ladders" / (key + ".parquet")
        if digest(path) != entry["ladders"]:
            raise ValueError("Depth file changed")
        quotes = pd.read_parquet(path)
        if len(quotes) != entry["detail"] or set(quotes.ticker) != {c for c in CORE if c.startswith(prefix)}:
            raise ValueError("Missing book")
        for ticker, frame in quotes.groupby("ticker"):
            prints = None
            if ticker == TICKER:
                tape = ticks / (day + ".parquet")
                if digest(tape) != records["files"][day]:
                    raise ValueError("Trade file changed")
                prints = pd.read_parquet(tape, columns=COLUMNS)
                rebuild(prints, stamp)
            yield sample(frame, prints, stamp)


def run(root, ticks, receipt, output):
    data = pd.concat(panel(root, ticks, receipt), ignore_index=True)
    if data.duplicated(["date", "ticker", "time_s"]).any() or not data.groupby("ticker").date.nunique().eq(30).all():
        raise ValueError("Unexpected sample calendar")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "samples.parquet"
    data.to_parquet(path, index=False)
    meta = dict(revision=DEPTH_REV, cutoff=END.isoformat(), source=digest(root / "depth.json"),
                trades=digest(receipt), code=digest(Path(__file__)), result=digest(path))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(data.groupby("ticker").agg(days=("date", "nunique"), grid=("time_s", "size"),
                                    observed=("obi1", "count"), level1=("ofi60_1", "count"),
                                    level10=("ofi60_10", "count"), delayed=("future_3_60", "count")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--ticks", type=Path, default=ROOT.parent / "public" / TICKER)
    p.add_argument("--receipt", type=Path, default=OUTPUT / "strict_bars.json")
    p.add_argument("--output", type=Path, default=RESULT)
    args = p.parse_args()
    run(args.root, args.ticks, args.receipt, args.output)
