"""Build a common calendar without using the latest security list as an eligibility filter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..intraday.ingest import read_state, paths
from ..intraday.sources import digest
from ..intraday.store import available
from . import DAILY, END, MINUTES, REPORT, ROOT, START

BASE = ("close", "high", "low", "amount", "factor", "cap", "ep", "bp", "turn")
PRICES = {"p935": 1, "p945": 3, "p1000": 6, "p1010": 8, "p1030": 12, "p1430": 42, "p1500": 48}
BARS = ("rv_bps", "down_rv_bps", "early_bps", "late_bps")
DTYPES = {**{k: "float32" for k in (*BASE, *PRICES)}, **{k: "uint16" for k in BARS},
          "st": "uint8", "inferred": "uint8", "active": "uint8", "usable": "uint8"}
SOURCES = ("panel", "daily", "valuation", "stock_basic", "index_daily")


class Market:
    def __init__(self, root, mode="r", dates=None, symbols=None):
        self.root = Path(root)
        if mode == "r":
            receipt = json.loads((self.root / "calendar.json").read_text(encoding="utf8"))
            if receipt["source"] != digest(Path(__file__)) or receipt["cutoff"] != END.isoformat():
                raise ValueError("Different input contract")
            dates, symbols = pd.DatetimeIndex(receipt["dates"]), pd.Index(receipt["symbols"])
        elif mode != "w+":
            raise ValueError("Unsupported access mode")
        self.dates, self.symbols = dates, symbols
        if (not dates.is_unique or not dates.is_monotonic_increasing or dates.max().date() > END
                or not symbols.is_unique or not symbols.is_monotonic_increasing):
            raise ValueError("Non-unique or unordered axes")
        self.shape = (len(dates), len(symbols))
        for key, dtype in DTYPES.items():
            a = np.lib.format.open_memmap(self.root / (key + ".npy"), mode=mode, dtype=dtype, shape=self.shape)
            if a.dtype != np.dtype(dtype) or a.shape != self.shape:
                raise ValueError(f"Unexpected array {key}")
            if mode == "w+":
                a[:] = np.nan if dtype == "float32" else (2 if key == "st" else 0)
            setattr(self, key, a)

    def coordinates(self, dates, names):
        i, j = self.dates.get_indexer(dates), self.symbols.get_indexer(names)
        if (i < 0).any() or (j < 0).any():
            raise ValueError("Unknown stock day")
        if pd.Index(i * len(self.symbols) + j).has_duplicates:
            raise ValueError("Repeated stock day")
        return i, j

    def finalize(self, signature):
        files = {}
        for k in DTYPES:
            getattr(self, k).flush()
            files[k] = digest(self.root / (k + ".npy"))
        meta = dict(signature, dates=self.dates.strftime("%Y-%m-%d").tolist(), symbols=self.symbols.tolist(),
                    files=files, cutoff=END.isoformat(), source=digest(Path(__file__)))
        tmp = self.root / "calendar.tmp"
        tmp.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf8")
        tmp.replace(self.root / "calendar.json")

    def verify(self):
        info = json.loads((self.root / "calendar.json").read_text(encoding="utf8"))
        if any(digest(self.root / (k + ".npy")) != info["files"][k] for k in DTYPES):
            raise ValueError("Market cache changed")
        return info


def capital(close, volume, turn, reported):
    """The feed omits floating capitalization at the end of the coverage window."""
    usable = (turn > 0) & (volume > 0) & (close > 0)
    inferred = ~(reported > 0) & usable
    value = np.where(inferred, volume * close * 100 / np.where(usable, turn, np.nan), reported)
    return np.where(value > 0, value, np.nan), inferred


def load_daily(db, market):
    count = 0
    for year in market.dates.year.unique():
        start = pd.Timestamp(year, 1, 1)
        stop = min(pd.Timestamp(year, 12, 31), pd.Timestamp(END))
        data = db.execute("""
          with p as (select * from panel where date between $first and $last),
               v as (select date, stock_code, turn, pe_ttm, pb_mrq from valuation where date between $first and $last),
               b as (select date, stock_code, volume from daily where date between $first and $last)
          select p.*, volume, turn, pe_ttm, pb_mrq,
             (case when left(stock_code, 1)='6' then 'SH' else 'SZ' end) || stock_code as symbol
          from p join v using(date, stock_code) join b using(date, stock_code)
          """, {"first": start, "last": stop}).df()
        i, j = market.coordinates(data.date, data.symbol)
        for key in ("close", "high", "low", "factor", "amount", "turn"):
            x = data[key].to_numpy(dtype=float, na_value=np.nan)
            getattr(market, key)[i, j] = np.where(x > 0, x, np.nan)
        market.st[i, j] = data.is_st.to_numpy(dtype=np.uint8, na_value=2)
        close, volume, turn, cap = (data[k].to_numpy(dtype=float, na_value=np.nan)
                                    for k in ("close", "volume", "turn", "circ_mv"))
        market.cap[i, j], market.inferred[i, j] = capital(close, volume, turn, cap)
        for column, field in (("pe_ttm", "ep"), ("pb_mrq", "bp")):
            multiple = data[column].to_numpy(dtype=float, na_value=np.nan)
            getattr(market, field)[i, j] = 1. / np.where(np.abs(multiple) > .01, multiple, np.nan)
        count += len(data)
        print("daily", year, len(data), flush=True)
    expected = db.execute("select count(*) from panel where date between ? and ?", [START, END]).fetchall()[0][0]
    if count != expected:
        raise ValueError("Daily joins lost or duplicated keys")
    return count


def bar_prices(delta, mask):
    """Only observations with a trade in the exact sampled minute are actionable."""
    if delta.shape != (len(mask), 49):
        raise ValueError("Bad five-minute layout")
    px = np.cumsum(delta, axis=1, dtype=np.int64)
    return {name: np.where(((mask >> i) & 1).astype(bool) & (px[:, i] > 0), px[:, i] * .01, np.nan)
            for name, i in PRICES.items()}


def load_minutes(market, files):
    count = 0
    columns = ["symbol", "date", "delta_fen", "traded_mask", "usable", "active", *BARS]
    for q, path in enumerate(files):
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(columns=columns, batch_size=130000, use_threads=False):
            i, j = market.coordinates(batch["date"].to_numpy(zero_copy_only=False),
                                      batch["symbol"].to_numpy(zero_copy_only=False))
            if (market.usable[i, j] != 0).any():
                raise ValueError("Repeated minute stock day across shards")
            delta = batch["delta_fen"].flatten().to_numpy().reshape(-1, 49)
            for name, x in bar_prices(delta, batch["traded_mask"].to_numpy()).items():
                getattr(market, name)[i, j] = x
            for key in ("active", "usable", *BARS):
                values = batch[key].to_numpy()
                if np.max(values) > np.iinfo(np.dtype(DTYPES[key])).max:
                    raise ValueError(f"Out-of-bounds {key}")
                getattr(market, key)[i, j] = values
            count += len(i)
        if q % 35 == 0:
            print("minute", q, len(files), count, flush=True)
    return count


def coverage(market):
    rows = []
    for year in market.dates.year.unique():
        period = market.dates.year == year
        for exchange in ("SH", "SZ", "BJ"):
            ix = np.ix_(period, market.symbols.str.startswith(exchange))
            traded = market.usable[ix] > 0
            eod = np.isfinite(market.close[ix])
            both = eod & np.isfinite(market.p1500[ix])
            agreement = both & (np.abs(market.close[ix] - market.p1500[ix]) <= .005)
            rows.append(dict(year=year, exchange=exchange, days=period.sum(),
                             stocks=(traded | eod).any(axis=0).sum(), minute_days=traded.sum(),
                             daily_days=eod.sum(), inferred=market.inferred[ix].sum(), paired=both.sum(),
                             equal_close=agreement.sum(), decisions=np.isfinite(market.p1000[ix]).sum(),
                             execution=np.isfinite(market.p1010[ix]).sum()))
    return pd.DataFrame(rows)


def build(daily, minutes, root, report):
    info, _ = read_state(minutes)
    available(info)
    files = paths(minutes, info, "days")
    parts = {k: v["days"] for k, v in info["shards"].items() if "days" in v}
    fingerprints = {k: digest(daily / (k + ".parquet")) for k in SOURCES}
    if any(digest(path) != parts[path.stem] for path in files):
        raise ValueError("Minute cache is stale")
    root.mkdir(parents=True, exist_ok=True)
    signature = dict(daily=fingerprints, minute=parts, policy=info["policy"])
    if (root / "calendar.json").exists():
        market = Market(root)
        saved = market.verify()
        if any(saved[k] != v for k, v in signature.items()):
            raise ValueError("Input version changed, use a new cache")
    else:
        with duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"}) as db:
            db.execute("set enable_progress_bar=false")
            for name in SOURCES:
                db.read_parquet(str(daily / (name + ".parquet"))).create_view(name)
            db.read_parquet([str(p) for p in files]).create_view("bars")
            dates = pd.DatetimeIndex(db.execute(
                "select distinct date from panel where date between ? and ? order by 1", [START, END]).df().date)
            names = db.execute("""select distinct symbol from bars union
                select (case when left(stock_code, 1)='6' then 'SH' else 'SZ' end) || stock_code
                from panel where date between ? and ? order by 1""", [START, END]).df().iloc[:, 0]
            market = Market(root, "w+", dates, pd.Index(names))
            signature["daily_count"] = load_daily(db, market)
        signature["minute_count"] = load_minutes(market, files)
        if signature["minute_count"] != sum(v["sessions"] for v in info["shards"].values()):
            raise ValueError("Minute day reconciliation failed")
        market.finalize(signature)
    stats = coverage(market)
    report.mkdir(parents=True, exist_ok=True)
    stats.to_csv(report / "coverage.csv", index=False)
    print(market.shape)
    print(stats.groupby("exchange").sum()[["minute_days", "daily_days", "inferred", "paired", "equal_close"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--minutes", type=Path, default=MINUTES)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    build(args.daily, args.minutes, args.root, args.report)
