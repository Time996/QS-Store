"""Fixed, past-only depth signals for deferring a pre-existing A-share order by 15s."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..brokerage import STANDARD, rates
from . import CORE, END
from .audit import REPORT
from .depth import DEPTH_REV, DEST, PREFIXES
from .order_flow import LEVELS, SESSIONS, STEP, book_grid
from .sources import digest

DAYS = tuple(f"2026-04-{n:02}" for n in (1, 2, 3, 7, 8, 9, 10, 13)) + tuple(
    f"2026-07-{n:02}" for n in (1, 2, 3, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 27, 28, 29, 30)
)
TRAIN, TEST = DAYS[:20], DAYS[20:]
METHODS = ("top", "pressure", "refill", "exhaustion", "agreement")
TARGET = "002130"
SHARES = 100
WINDOW, HOLD, DELAYS = 30, 15, (3, 12)


def positions(book):
    """Both endpoint pairs must fit in one continuous session, even before quotes are known."""
    return np.arange(WINDOW // STEP, len(book[0]) - (max(DELAYS) + HOLD) // STEP, WINDOW // STEP)


def refill(price, volume):
    """Amounts lost then restored on consecutive snapshots at exactly the same best price."""
    same = np.diff(price, axis=1) == 0
    delta = np.diff(volume, axis=1)
    amount = np.minimum(-delta[:, :-1], delta[:, 1:]).clip(min=0)
    return np.where(same[:, :-1] & same[:, 1:], amount, 0.).sum(axis=1)


def features(book):
    """One row per 30s clock. The four columns share the full trailing depth requirement."""
    _, bid, ask, bq, aq = book
    ix = positions(book)[:, None] + np.arange(-WINDOW // STEP, 1)
    weights = 1. / np.arange(1, LEVELS + 1)
    b, a = bq @ weights, aq @ weights
    stack = ((b - a) / (b + a))[ix]
    old, recent = stack[:, :-3].mean(axis=1), stack[:, -3:].mean(axis=1)
    persistent = np.where(old * recent > 0, np.sign(old) * np.minimum(abs(old), abs(recent)), 0.)
    bp, ap, bv, av = (x[ix, 0] for x in (bid, ask, bq, aq))
    top = (bv[:, -1] - av[:, -1]) / (bv[:, -1] + av[:, -1])
    restored = (refill(bp, bv) - refill(ap, av)) / (bv + av).mean(axis=1)
    move = (bp[:, -1] + ap[:, -1]) - (bp[:, 0] + ap[:, 0])
    reversal = np.where((old * move > 0) & (old * recent < 0), recent - old, 0.)
    x = np.column_stack((top, persistent, restored, reversal))
    x[~np.isfinite(stack).all(axis=1)] = np.nan
    return x


def thresholds(history):
    if set(history) != set(TRAIN):
        raise ValueError("Only the fixed 20 calibration days may supply thresholds")
    x = np.concatenate([history[day] for day in TRAIN])
    valid = x[np.isfinite(x).all(axis=1)]
    if not len(valid):
        raise ValueError("No observable calibration windows")
    return np.quantile(abs(valid), .8, axis=0)


def decide(x, limits):
    """Positive defers a sale, negative defers a buy. Never infer a side from missing data."""
    if x.ndim != 2 or x.shape[1] != 4 or np.shape(limits) != (4,) or not np.isfinite(limits).all() or (limits < 0).any():
        raise ValueError("Expected four non-negative calibrated limits")
    vote = np.where(abs(x) > limits, np.sign(x), 0.)
    count = vote[:, 1:].sum(axis=1)
    out = np.column_stack((vote, np.where(abs(count) >= 2, np.sign(count), 0.)))
    out[~np.isfinite(x).all(axis=1)] = np.nan
    return out


def price_bounds(code, prev):
    """Board limits in 1/10000 yuan, half up to the nearest fen, ordinary sample days only."""
    if code not in CORE or not np.isfinite(prev) or prev <= 0 or prev % 100:
        raise ValueError("Invalid reference close")
    width = 20 if code.startswith("30") else 10
    return tuple((int(prev) * (100 + change) + 5000) // 10000 * 100 for change in (-width, width))


def net_cash(price, day, buy):
    amount = price * SHARES / 1e4
    transfer, stamp = rates(day)
    commission = np.maximum(amount * STANDARD.commission_bp / 1e4, STANDARD.minimum)
    fees = commission + amount * (transfer + (0. if buy else stamp)) / 1e4
    return amount + fees if buy else amount - fees


def outcomes(book, bounds, day, delay):
    """Direction and two distinct same-side cash differences. No round trip or inferred fills."""
    if day not in TEST or delay not in DELAYS:
        raise ValueError("Unregistered label date or delay")
    _, bid, ask, bq, aq = book
    start = positions(book) + delay // STEP
    pair = np.column_stack((start, start + HOLD // STEP))
    b, a = bid[pair, 0], ask[pair, 0]
    mid = .5 * (a + b)
    direction = np.sign(mid[:, 1] - mid[:, 0])
    size = ((bq[pair, 0] >= SHARES) & (aq[pair, 0] >= SHARES)).all(axis=1)
    inside = ((b > bounds[0]) & (a < bounds[1])).all(axis=1)
    buy, sale = net_cash(a, day, True), net_cash(b, day, False)
    unit = 1e8 / (SHARES * mid[:, 0])
    return np.column_stack((direction, size, inside, (buy[:, 0] - buy[:, 1]) * unit, (sale[:, 1] - sale[:, 0]) * unit))


def partition_index(root):
    receipt = json.loads((root / "depth.json").read_text(encoding="utf8"))
    policy, parts = receipt["policy"], receipt["parts"]
    expected = {f"{day}_{prefix}" for day in DAYS for prefix in PREFIXES}
    if (policy["version"] != 1 or policy["revision"] != DEPTH_REV or policy["prefixes"] != sorted(PREFIXES)
            or policy["core"] != sorted(CORE) or policy["cutoff"] != END.isoformat()
            or set(parts) != expected or policy["planned"] != len(expected)):
        raise ValueError("Unrecognized source, dates or missing partitions")
    return parts


def books(root, parts, day):
    if day not in DAYS:
        raise ValueError("Out-of-scope day")
    for prefix in sorted({code[:2] for code in CORE}):
        key = f"{day}_{prefix}"
        meta = parts[key]
        path = root / "ladders" / f"{key}.parquet"
        if meta["name"] != f"data/l2_snapshots/trade_date={day}/code_prefix={prefix}/part-00000.parquet" or digest(path) != meta["ladders"]:
            raise ValueError("Changed depth input")
        quotes = pd.read_parquet(path, use_threads=False)
        if len(quotes) != meta["detail"] or set(quotes.ticker) != {c for c in CORE if c.startswith(prefix)}:
            raise ValueError("Changed coverage")
        for ticker, q in quotes.groupby("ticker", sort=True):
            if q.prev_close_x10000.nunique(dropna=False) != 1:
                raise ValueError("Inconsistent reference close")
            yield ticker, price_bounds(ticker, q.prev_close_x10000.iloc[0]), [book_grid(q, *s) for s in SESSIONS]


def paired(y):
    return np.isfinite(y).all(axis=1) & (y[:, 1] == 1) & (y[:, 2] == 1)


def savings(vote, quotes):
    """Means per incoming order, with an equally likely buy or existing inventory sale."""
    if not len(vote):
        raise ValueError("No paired executions on a stock-day")
    buy, sell = vote < 0, vote > 0
    buy_gain, sell_gain = quotes[:, 3] - 1., quotes[:, 4] - 1.
    b, s = (buy * buy_gain).mean(), (sell * sell_gain).mean()
    net = .5 * (b + s)
    wait = .5 * (buy.mean() + sell.mean())
    random = .5 * (buy.mean() * buy_gain.mean() + sell.mean() * sell_gain.mean())
    return dict(buy_bp=b, sell_bp=s, wait_rate=wait, fees_bp=net + wait, net_bp=net, stress_bp=net - 4 * wait,
                random_bp=random, excess_bp=net - random)


def daily(day, ticker, votes, y, later):
    known = np.isfinite(votes).all(axis=1)
    direction = y[:, 0]
    labeled = known & np.isfinite(direction)
    matched = known & paired(y)
    common = matched & paired(later)
    for method, vote in zip(METHODS, votes.T):
        stats = dict(date=day, ticker=ticker, method=method, grid_n=len(vote), observed_n=known.sum(), labeled_n=labeled.sum(),
                     thin_n=(labeled & (y[:, 1] == 0)).sum(), limit_n=(labeled & (y[:, 1] == 1) & (y[:, 2] == 0)).sum(),
                     pairs_n=matched.sum(), common_n=common.sum())
        for side, sign in (("buy", -1), ("sell", 1)):
            trigger = vote == sign
            stats.update({f"{side}_{key}_n": (trigger & mask).sum() for key, mask in (
                ("signals", known), ("hits", direction == sign), ("moves", labeled & (direction != 0)),
                ("flat", direction == 0), ("pairs", matched))})
        stats.update(savings(vote[matched], y[matched]))
        stats["common_bp"] = savings(vote[common], y[common])["net_bp"]
        stats["lag12_bp"] = savings(vote[common], later[common])["net_bp"]
        yield stats


def evaluate(root):
    parts = partition_index(root)
    history = {code: {} for code in CORE}
    for day in TRAIN:
        for code, _, sessions in books(root, parts, day):
            history[code][day] = np.concatenate([features(book) for book in sessions])
    limits = {code: thresholds(history[code]) for code in CORE}
    for day in TEST:
        for code, bounds, sessions in books(root, parts, day):
            x = np.concatenate([features(book) for book in sessions])
            votes = decide(x, limits[code])
            labels = [np.concatenate([outcomes(book, bounds, day, d) for book in sessions]) for d in DELAYS]
            yield from daily(day, code, votes, *labels)


def summarize(days):
    expected = pd.MultiIndex.from_product([TEST, CORE, METHODS], names=["date", "ticker", "method"])
    if not days.set_index(expected.names).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected each stock-day and method exactly once")
    numeric = [key for key in days if key.endswith(("_n", "_bp", "_rate"))]
    aggregate = {key: "sum" if key.endswith("_n") else "mean" for key in numeric}
    peers = days.loc[days.ticker != TARGET].groupby(["date", "method"], as_index=False).agg(aggregate)
    panel = pd.concat([days, peers.assign(ticker="other5")], ignore_index=True)
    draw = np.random.default_rng(1729).integers(0, len(TEST), size=(9999, len(TEST)))
    for (ticker, method), block in panel.groupby(["ticker", "method"]):
        block = block.sort_values("date")
        stats = dict(ticker=ticker, method=method, days=len(block), positive_days=(block.net_bp > 0).sum())
        stats.update(block.agg(aggregate).to_dict())
        for key in ("net", "excess"):
            values = block[key + "_bp"].to_numpy()
            stats[key + "_low"], stats[key + "_high"] = np.quantile(values[draw].mean(axis=1), [.025, .975])
        for side in ("buy", "sell"):
            n = stats[f"{side}_moves_n"]
            stats[f"{side}_hit"] = stats[f"{side}_hits_n"] / n if n else np.nan
        stats["coverage"] = (stats["buy_signals_n"] + stats["sell_signals_n"]) / stats["grid_n"]
        yield stats


def run(root, output):
    import pyarrow as pa
    cpu, io = pa.cpu_count(), pa.io_thread_count()
    try:
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        daily_stats = pd.DataFrame(evaluate(root))
    finally:
        pa.set_cpu_count(cpu)
        pa.set_io_thread_count(io)
    result = pd.DataFrame(summarize(daily_stats))
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("days", daily_stats), ("summary", result)):
        frame.to_csv(output / f"lob_timing_{name}.csv", index=False, float_format="%.10g")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEST)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    report = run(args.root, args.output)
    print(report.loc[report.ticker.isin([TARGET, "other5"]), ["ticker", "method", "coverage", "net_bp", "excess_bp"]])
