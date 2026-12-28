"""Reconcile each depth ticker-day with trades metadata and unadjusted OHLCV."""

from pathlib import Path
import argparse
import json

import duckdb
import pandas as pd

from . import CORE, END, ROOT
from .depth import DEST, validate
from .sources import TRADE_CALENDAR, digest, fetch


def reconcile(root, state, calendar, daily):
    parts = [str(root/"bins"/(p+".parquet")) for p in state["parts"]]
    with duckdb.connect(config={"threads": 2, "memory_limit": "900MB"}) as db:
        db.read_parquet(parts, filename=True).create_view("book")
        db.read_parquet(str(calendar)).create_view("ticks")
        db.read_parquet(str(daily)).create_view("daily")
        rows = db.execute("""
            with bins as (
                select cast(regexp_extract(filename,'[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}[.]parquet$')[:10] as date) as date,
                    ticker, max(observed) filter(where span=0) as snapshots, countif(span=0) as day_rows,
                    sum(observed) filter(where span=30) as regular, sum(n1) filter(where span=30) as top_valid,
                    sum(n10) filter(where span=30) as ten_valid, max(cumulative_trades) filter(where span=0) as prints,
                    max(cumulative_volume) filter(where span=0) as shares,
                    max(last_x10000) filter(where span=0) as last_price,
                    max(last_ms) filter(where span=0) as last_ms
                from book group by 1,2
            )
            select b.*, t.row_count as scheduled, d.volume, d.close
            from bins b
            left join ticks t on t.ticker=b.ticker and cast(t.trade_date as date)=b.date and t.trade_date<=?
            left join daily d on b.ticker=d.stock_code and b.date=d.date and d.date<=?
            order by b.date,b.ticker""", [END.isoformat(), END]).df()
    if rows.date.isna().any() or rows.date.gt(pd.Timestamp(END)).any() or rows.duplicated(["date","ticker"]).any() or rows.day_rows.ne(1).any():
        raise ValueError("Unexpected keys or join multiplicity")
    for c in ("snapshots", "regular", "top_valid", "ten_valid"):
        rows[c] = rows[c].fillna(0).astype("int64")
    rows["stocks"] = 1
    rows["calendar"] = rows.scheduled.notna()
    rows["count_match"] = rows.prints.eq(rows.scheduled).fillna(False)
    rows["stops_at_1500"] = rows.last_ms.eq(54_000_000)
    rows["before_1500"] = rows.last_ms.lt(54_000_000)
    rows["less_than_calendar"] = rows.prints.lt(rows.scheduled).fillna(False)
    rows["daily"] = rows.volume.notna() & rows.close.notna()
    rows["volume_match"] = rows.shares.sub(rows.volume).abs().le((rows.volume * 1e-6).clip(lower=1)).fillna(False)
    rows["close_match"] = (rows.last_price / 10000 - rows.close).abs().lt(.005).fillna(False)
    rows["joint"] = rows.count_match & rows.volume_match & rows.close_match
    return rows


COUNTS = ["stocks", "snapshots", "regular", "top_valid", "ten_valid", "calendar", "count_match", "daily",
          "volume_match", "close_match", "joint", "stops_at_1500", "before_1500", "less_than_calendar"]


def audit(root, calendar, daily, report=None):
    info = json.loads((root/"depth.json").read_text(encoding="utf8"))
    validate(root, info)
    if digest(calendar) != TRADE_CALENDAR.sha:
        raise ValueError("Expected pinned trade calendar")
    rows = reconcile(root, info, calendar, daily)
    entries = list(info["parts"].values())
    if (rows.snapshots.sum() != sum(e["observations"] for e in entries)
            or rows.ten_valid.sum() != sum(e["ten_valid"] for e in entries)):
        raise ValueError("Partition ledger mismatch")
    sums = {k: int(rows[k].sum()) for k in COUNTS}
    result = dict(source=info["policy"]["revision"], trade_calendar=TRADE_CALENDAR.revision,
                  daily_sha256=digest(daily), cutoff=END.isoformat(), completed=len(entries), planned=info["policy"]["planned"],
                  codes=rows.ticker.nunique(), dates=rows.date.nunique(), totals=sums,
                  detail_rows=sum(e["detail"] for e in entries),
                  detail_repeated_times=sum(e["repeated_clocks"] for e in entries))
    print(json.dumps(result, indent=2))
    if report:
        if result["completed"] != result["planned"]:
            raise ValueError("A partial audit can be inspected but not published")
        report.mkdir(parents=True, exist_ok=True)
        (report/"depth.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
        rows.groupby("date")[COUNTS].sum().rename(columns={"stocks":"stock_days"}).to_csv(report/"depth_dates.csv")
        rows[rows.ticker.isin(CORE)].groupby("ticker")[COUNTS].sum().rename(columns={"stocks":"stock_days"}).to_csv(report/"depth_core.csv")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--calendar", type=Path, default=ROOT.parent/"prints/calendar.parquet")
    p.add_argument("--daily", type=Path, default=ROOT.parent/"expanded/daily.parquet")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    audit(args.root, fetch(TRADE_CALENDAR, args.calendar), args.daily, args.report)
