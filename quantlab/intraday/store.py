"""Read a verified intraday store. Partial stores are explicit and never silently pooled."""

from datetime import date
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from . import END, ROOT, START
from .grid import CLOCK, decode
from .ingest import paths, read_state, verify


def totals(info):
    shards = list(info["shards"].values())
    return {**info["policy"], "completed": len(shards),
            **{key: sum(row[key] for row in shards) for key in
               ("bytes", "rows", "sessions", "detail_rows", "overlap_rows")}}


def available(info, allow_partial=False):
    if not allow_partial and len(info["shards"]) != info["policy"]["planned"]:
        raise ValueError("Incomplete store. Resume ingest or explicitly request a partial diagnostic.")


def market_day(market, day):
    if not START <= day <= END:
        raise ValueError("Outside frozen window")
    d = (day - START).days
    m = pd.DataFrame({k: values[d] for k, values in market.items()}, index=CLOCK)
    m.index.name = "minute"
    m["open_breadth"] = (m.up - m.down) / m.vs_open_n.replace(0, np.nan)
    return m


def load(root, info, name, symbol, start=START, end=END):
    if not START <= start <= end <= END:
        raise ValueError("Outside frozen window")
    if name not in {"days", "minutes"}:
        raise ValueError(name)
    if name == "minutes" and symbol[2:] not in info["policy"]["focus"]:
        raise ValueError("No full detail retained for this stock. Use --only in another store.")
    files = paths(root, info, name)
    if not files:
        raise ValueError("No data files")
    ds_filter = (ds.field("symbol") == symbol) & (ds.field("date") >= start) & (ds.field("date") <= end)
    t = ds.dataset([str(f) for f in files], format="parquet").to_table(filter=ds_filter, use_threads=False)
    if not len(t):
        raise ValueError("No matching records")
    if name == "days":
        px = decode(t["delta_fen"])
        flags = t["traded_mask"].to_numpy()[:, None] >> np.arange(49, dtype=np.uint64)
        return pd.DataFrame({"date": np.repeat(t["date"].to_numpy(), 49), "minute": np.tile(CLOCK[::5], len(t)),
                             "close_fen": pd.array(px.ravel(), dtype="Int32"), "traded": (flags & 1).ravel().astype(bool)}
                            ).replace({"close_fen": {0: pd.NA}}).sort_values(["date", "minute"]).reset_index(drop=True)
    return t.to_pandas().sort_values(["date", "minute"]).reset_index(drop=True)


def bars5(frame):
    """Exact five-minute OHLCV for retained detail. 09:30 is never double-counted."""
    if frame.empty or frame.symbol.nunique() != 1 or frame.duplicated(["date", "minute"]).any():
        raise ValueError("Provide one stock with unique minutes")
    if not frame.minute.isin(CLOCK).all():
        raise ValueError("Unexpected minute")
    f = frame[frame.minute > 570].sort_values(["date", "minute"]).copy()
    f["end"] = ((f.minute + 4) // 5) * 5
    f["valid"] = f.low.gt(0) & f.close.between(f.low, f.high) & f.open.between(f.low, f.high)
    f["unsafe"] = (f.shares > 0) & ((f["flags"] & 55).ne(0) | f.value_fen.isna() | (f.value_fen <= 0))
    b = f.groupby(["date", "end"], sort=True).agg(
        count=("minute", "size"), good=("valid", "all"), unsafe=("unsafe", "any"),
        open_fen=("open", "first"), high_fen=("high", "max"), low_fen=("low", "min"),
        close_fen=("close", "last"), shares=("shares", "sum"), known_fen=("value_fen", "sum"))
    b["complete"] = b["good"] & (b["count"] == 5)
    b["vwap"] = (b.known_fen / 100 / b.shares.replace(0, np.nan)).where(b.complete & ~b.unsafe)
    b.loc[~b.complete, ["open_fen", "high_fen", "low_fen", "close_fen", "shares", "known_fen"]] = np.nan
    return b.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("view", choices=["status", "market", "closes", "minute", "5m"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--date", type=date.fromisoformat)
    p.add_argument("--symbol", default="SZ002130")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    info, market = read_state(args.root)
    if args.verify:
        verify(args.root, info)
    if args.view == "status":
        print(json.dumps(totals(info), ensure_ascii=False, indent=2))
        return
    if args.date is None:
        p.error("--date is required for this view")
    available(info, args.partial)
    if args.view == "market":
        f = market_day(market, args.date).reset_index()
    else:
        f = load(args.root, info, "days" if args.view == "closes" else "minutes", args.symbol, args.date, args.date)
        if args.view == "5m":
            f = bars5(f)
    print(f.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
