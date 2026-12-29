"""Cross-sectional observations at 10:00 with explicit history, label and fill clocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..intraday.sources import digest
from . import DAILY, END, REPORT, ROOT
from .source import Market

DAILY_FACTORS = (
    "size", "money", "quiet", "dry", "volume_jump", "illiquidity",
    "fade1", "fade5", "trend20", "momentum", "distance52", "formation", "continuity",
    "high55", "pullback", "location", "support", "calm", "low_downside",
    "low_max", "overnight", "daytime", "overnight_reversal",
)
HISTORY = ("low_rv", "downside_share", "early_share", "late_share", "late_drift", "closing_pressure")
MORNING = ("gap35", "open_move", "last15", "shock", "shock_risk", "release55")
VALUATION = ("ep", "bp")
FACTORS = DAILY_FACTORS + HISTORY + MORNING + VALUATION


def clocks(dates):
    """First session of each trading week and month. No dependence on next week's dates."""
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Expected ordered calendar")
    week = ~dates.to_period("W-FRI").duplicated()
    month = ~dates.to_period("M").duplicated()
    sample = (week | month | (dates == dates[-1])) & (dates.year >= 2012)
    return pd.DataFrame(dict(t=np.flatnonzero(sample), date=dates[sample],
                             week=week[sample], month=month[sample]))


def limit_band(symbols, dates, st):
    """Conservative ST filter for ordinary shares and 20% boards after reform."""
    tech = (symbols.str.startswith("SH68")[None, :] |
            (symbols.str.startswith("SZ30")[None, :] & (dates >= "2020-08-24")[:, None]))
    return np.where(tech, .20, np.where(st == 1, .05, .10))


def restrictions(price, ref, band, st):
    """Flags are checked only at execution. An upper lock can still permit a sale."""
    upper = np.floor(ref * (1 + band) * 100 + .50001) / 100
    lower = np.floor(ref * (1 - band) * 100 + .50001) / 100
    observable = np.isfinite(price) & (price > 0) & (ref > 0) & np.isfinite(ref) & (st != 2)
    ok = observable & (price >= lower - .005) & (price <= upper + .005)
    return ok & (price < upper - .005) & (st == 0), ok & (price > lower + .005)


def shift(x, periods=1):
    if periods <= 0:
        raise ValueError("History lag must be positive")
    out = np.full_like(x, np.nan, dtype=float)
    out[periods:] = x[:-periods]
    return out


def rolling(x, n, op="mean", minimum=None):
    f = pd.DataFrame(x).rolling(n, min_periods=minimum)
    return getattr(f, op)().to_numpy()


def labels(m, cols, times, available):
    """A blocked entry stays in cash. Exit restrictions are kept as a separate flag."""
    close = m.close[:, cols].astype(float)
    factor = m.factor[:, cols].astype(float)
    adj = close * factor
    mark = pd.DataFrame(adj).ffill().to_numpy()
    price = m.p1010[:, cols].astype(float)
    st = m.st[:, cols]
    ref = shift(mark) / factor
    band = limit_band(m.symbols[cols], m.dates, st)
    enter, sell = restrictions(price, ref, band, st)
    now = price * factor
    i, j = np.where(available)
    row = times[i]
    fills = enter[row, j]
    out = {"blocked": ~fills}
    for h in (5, 20):
        known = row + h < len(m.dates)
        end = np.minimum(row + h, len(m.dates) - 1)
        final = now[end, j]
        valid = np.isfinite(final) & (final > 0)
        exit_mark = np.where(valid, final, mark[end - 1, j])
        out[f"limited{h}"] = known & fills & ~sell[end, j]
        ret = exit_mark / np.where(fills, now[row, j], np.nan) - 1
        out[f"r{h}"] = np.where(known, np.where(fills, ret, 0.), np.nan).astype("float32")
    return out


def block(m, cols, times, opens):
    """Generate one column block. Every daily feature is indexed through yesterday."""
    def raw(key):
        return np.asarray(getattr(m, key)[:, cols], dtype=float)
    factor = raw("factor")
    c = raw("close") * factor
    high = raw("high") * factor
    low = raw("low") * factor
    amount, cap = raw("amount"), raw("cap")
    prev = shift(c)
    r = c / prev - 1
    risk = rolling(r, 20, "std")
    average = rolling(amount, 20)
    am = raw("p1000")[times]
    adj_am = am * np.where(np.isfinite(factor[times]), factor[times], factor[times - 1])
    eligible = ((m.st[times-1, cols] == 0) & (cap[times-1] > 0) & (average[times-1] >= 50_000_000)
                & np.isfinite(c[times-121]) & np.isfinite(risk[times-1]) & (am > 0))
    i, j = np.where(eligible)
    row = times[i]
    prior = row - 1
    out = {"t": row.astype("int16"), "sid": (cols.start + j).astype("int16"),
           "adv": average[prior, j].astype("float32"), "inferred": m.inferred[prior, cols.start + j].astype(bool)}
    def record(name, values):
        z = values[prior, j]
        out[name] = np.where(np.isfinite(z), z, np.nan).astype("float32")
    record("size", cap)
    record("money", average)
    record("quiet", -average / cap)
    record("dry", -rolling(amount, 5) / average)
    record("volume_jump", amount / average)
    record("illiquidity", rolling(abs(r) / amount * 1e9, 20))
    record("fade1", -r)
    record("fade5", 1 - c / shift(c, 5))
    record("trend20", c / shift(c, 20) - 1)
    record("momentum", shift(c, 5) / shift(c, 60) - 1)
    record("distance52", c / rolling(c, 252, "max"))
    pret = shift(c, 21) / shift(c, 252) - 1
    signs = rolling(shift(np.sign(r), 21), 231)
    record("formation", np.where(np.isfinite(signs), pret, np.nan))
    record("continuity", np.sign(pret) * signs)
    ceiling = rolling(high, 55, "max")
    record("high55", c / ceiling)
    record("pullback", rolling(c, 20) / c - 1)
    loc = (c - low) / np.where(high > low, high - low, np.nan)
    record("location", loc)
    record("support", rolling((c - low) / prev * (r < 0), 10))
    record("calm", -risk)
    record("low_downside", -rolling(np.minimum(r, 0)**2, 20))
    record("low_max", -rolling(r, 21, "max"))
    opening = opens * factor
    gap = np.log(opening / prev)
    record("overnight", rolling(gap, 21, "sum"))
    record("daytime", rolling(np.log(c / opening), 21, "sum"))
    record("overnight_reversal", -gap)
    rv = raw("rv_bps")
    good = (raw("usable") >= 235) & (raw("active") >= 120) & (rv > 0)
    def history(values):
        return rolling(np.where(good, values, np.nan), 20, minimum=15)
    record("low_rv", -history(rv))
    record("downside_share", history((raw("down_rv_bps") / np.where(rv > 0, rv, np.nan))**2))
    record("early_share", history(raw("early_bps")))
    record("late_share", history(raw("late_bps")))
    late = np.log(raw("close") / raw("p1430"))
    record("late_drift", history(late))
    record("closing_pressure", history(late * raw("late_bps")))
    for key in VALUATION:
        record(key, raw(key))
    p935 = m.p935[row, cols.start+j]
    p945 = m.p945[row, cols.start+j]
    shock = adj_am[i, j] / c[prior, j] - 1
    out["gap35"] = (p935 * (adj_am[i, j] / am[i, j]) / c[prior, j] - 1).astype("float32")
    out["open_move"] = (am[i, j] / p935 - 1).astype("float32")
    out["last15"] = (am[i, j] / p945 - 1).astype("float32")
    out["shock"] = shock.astype("float32")
    out["shock_risk"] = (shock / np.maximum(risk[prior, j], .005)).astype("float32")
    out["release55"] = (adj_am[i, j] / ceiling[prior, j] - 1).astype("float32")
    out["uptrend"] = c[prior, j] > rolling(c, 20)[prior, j]
    out.update(labels(m, cols, times, eligible))
    return pd.DataFrame(out)


def daily_open(daily, m):
    values = np.full(m.shape, np.nan, dtype="float32")
    columns = ["stock_code", "date", "open"]
    for batch in pq.ParquetFile(daily / "daily.parquet").iter_batches(
            columns=columns, batch_size=400000, use_threads=False):
        data = batch.to_pandas()
        data = data[data.date.between(m.dates[0], m.dates[-1])]
        symbols = np.where(data.stock_code.str.startswith("6"), "SH", "SZ") + data.stock_code
        i, j = m.coordinates(data.date, symbols)
        values[i, j] = data.open.where(data.open > 0)
    return values


def compute(root, daily, report):
    m = Market(root)
    info = m.verify()
    if digest(daily / "daily.parquet") != info["daily"]["daily"]:
        raise ValueError("Unexpected daily open source")
    schedule = clocks(m.dates)
    times = schedule.t.to_numpy()
    if min(times) < 252:
        raise ValueError("Insufficient history")
    opens = daily_open(daily, m)
    file = root / "signals.parquet"
    temp = file.with_suffix(".tmp")
    writer = None
    try:
        for start in range(0, len(m.symbols), 160):
            cols = slice(start, min(start + 160, len(m.symbols)))
            if m.symbols[cols].str.startswith("BJ").all():
                continue
            frame = block(m, cols, times, opens[:, cols].astype(float))
            if frame.empty:
                continue
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
            writer.write_table(table)
            print("signals", start, len(frame), flush=True)
    finally:
        if writer:
            writer.close()
    with duckdb.connect(config={"threads": 2, "memory_limit": "650MB"}) as db:
        db.read_parquet(str(temp)).create_view("signals")
        count = db.execute("""select t,count(*) as stocks, count(distinct sid) as unique_names,
            sum(inferred) as estimated, sum(blocked) as blocked, sum(limited20) as limited20,
            count(r20) as labels, avg(uptrend::int) as breadth, median(shock) as market_move
            from signals group by t order by t""").df()
    if not (count.stocks == count.unique_names).all() or len(count) != len(schedule):
        raise ValueError("Incomplete or repeated cross sections")
    stats = schedule.merge(count, on="t", validate="one_to_one")
    temp.replace(file)
    result = dict(data=digest(root / "calendar.json"), code=digest(Path(__file__)), result=digest(file))
    file.with_suffix(".json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf8")
    stats.to_parquet(root / "schedule.parquet", index=False)
    report.mkdir(exist_ok=True, parents=True)
    summary = stats.groupby(stats.date.dt.year).agg(
        dates=("t", "count"), weeks=("week", "sum"), months=("month", "sum"), rows=("stocks", "sum"),
        median=("stocks", "median"), minimum=("stocks", "min"), maximum=("stocks", "max"),
        estimated=("estimated", "sum"), blocked=("blocked", "sum"), limited20=("limited20", "sum"),
        labels=("labels", "sum"))
    summary.to_csv(report / "universe.csv")
    print(summary.tail())
    print("observations", len(schedule), stats.stocks.sum(), flush=True)


def verify(root):
    file = root / "signals.parquet"
    meta = json.loads(file.with_suffix(".json").read_text(encoding="utf8"))
    if (digest(root / "calendar.json") != meta["data"] or digest(file) != meta["result"]
            or digest(Path(__file__)) != meta["code"]):
        raise ValueError("Signal contract changed")
    return file


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    compute(args.root, args.daily, args.report)
