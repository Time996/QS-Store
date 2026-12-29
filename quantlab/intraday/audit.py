"""Reconcile a full minute archive to market counters and independent daily-file aggregates."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import argparse
import json

import duckdb
import pandas as pd
import numpy as np

from . import ROOT, START, END, CORE
from .ingest import paths, read_state, verify
from .store import totals, available
from .sources import digest

REPORT = ROOT.parents[2]/"reports/intraday"


def reconcile(db, start, end):
    """Use a full join so missing or suspended days are not discarded from either denominator."""
    if not START <= start <= end <= END:
        raise ValueError("Outside the pinned window")
    return db.execute("""
        with m as (
            select symbol,substr(symbol,3) as code,date,observations,usable,active,reliable,missing_value,
                   flags,close_fen,daily_shares,known_yuan from bars where date between ? and ?
        ), d as (
            select stock_code,date::date as day,close,volume,amount from daily where date between ? and ?
        ), stats as (
            select year(coalesce(m.date,d.day)) as yr,coalesce(left(m.symbol,2),'daily_only') as exchange,
              case when m.code in (select unnest(?)) then m.code else 'other' end as focus,
              coalesce(m.date,d.day) as trade_date,coalesce(m.code,d.stock_code) as code,
              observations,usable,active,reliable,missing_value,flags,daily_shares,
              d.stock_code is not null as has_daily,
              (m.daily_shares>0 and d.volume>0 and d.close>0) as paired,
              abs(m.close_fen/100.-d.close)<.005 as close_ok,
              abs(m.daily_shares-d.volume)<=greatest(100.,d.volume*.001) as volume_ok,
              (m.active=m.reliable and d.amount>0) as clean,
              abs(m.known_yuan-d.amount)<=greatest(1.,d.amount*.001) as amount_ok
            from m full outer join d on m.code=d.stock_code and m.date=d.day
        )
        select yr as year,exchange,focus,count(*) as all_keys,
          count(distinct (code,trade_date)) as distinct_keys,
          count(observations) as stock_days,countif(has_daily) as daily_days,
          countif(has_daily and observations is not null) as joined,
          countif(observations is not null and not has_daily) as minute_only,
          countif(daily_shares=0) as zero_volume,
          countif(observations=241) as full_241,countif(observations=240) as slots_240,
          countif(observations<240) as partial,countif((flags & 4)>0) as rounded_volume,
          countif(paired) as comparable,countif(paired and close_ok) as close_match,
          countif(paired and volume_ok) as volume_match,countif(paired and close_ok and volume_ok) as both_match,
          countif(paired and clean) as amount_comparable,countif(paired and clean and amount_ok) as amount_match,
          sum(observations) as observations,sum(usable) as usable,sum(active) as active,
          sum(reliable) as reliable,sum(missing_value) as missing_value
        from stats group by 1,2,3 order by 1,2,3
        """, [start,end,start,end,list(CORE)]).df().fillna(0)


def check_counts(df, market, total):
    if (df.all_keys!=df.distinct_keys).any():
        raise ValueError("Duplicate stock day in minute or daily source")
    counts = {k:int(df[k].sum()) for k in df.columns if k not in {"focus","year","exchange"}}
    if counts["stock_days"]!=total["sessions"] or counts["observations"]!=total["rows"]:
        raise ValueError("Input and stock-day counters disagree")
    if counts["stock_days"]!=counts["full_241"]+counts["slots_240"]+counts["partial"]:
        raise ValueError("Unclassified minutes")
    for name, key in [("usable","quotes"),("active","active"),("reliable","clean_n")]:
        if counts[name]!=int(market[key].sum()):
            raise ValueError("Market breadth disagrees with stock-day counts")
    return counts


def run(root, daily, report):
    info, market = read_state(root)
    available(info)
    if info["policy"].get("scope") or set(info["policy"]["exchanges"])!={"BJ","SH","SZ"}:
        raise ValueError("Expected a full three-exchange ingest")
    verify(root,info)
    total = totals(info)
    yearly = []
    with duckdb.connect(config={"threads":1,"memory_limit":"1700MB","preserve_insertion_order":"false"}) as db:
        db.execute("set enable_progress_bar=false")
        db.read_parquet([str(p) for p in paths(root,info,"days")]).create_view("bars")
        db.read_parquet(str(daily)).create_view("daily")
        for year in range(START.year,END.year+1,2):
            yearly.append(reconcile(db,date(year,1,1),min(date(year+1,12,31),END)))
            print(year, "through",min(year+1,END.year),flush=True)
        names, sessions = db.execute("select count(distinct symbol),count(distinct date) from bars").fetchall()[0]
        details = db.read_parquet([str(p) for p in paths(root,info,"minutes")])
        details.create_view("tape")
        stocks = db.execute("""select symbol,count(distinct date) as stock_days,count(*) as observations,
          countif(minute=570) as opening_rows,countif(shares>0) as positive_volume,
          countif((flags&4)>0) as rounded,countif((flags&32)>0) as uncertain,
          countif((flags&55)=0 and shares>0 and value_fen>0) as clean
          from tape group by 1 order by 1""").df()
    stats = pd.concat(yearly,ignore_index=True)
    for col in stats.columns.difference(["exchange","focus"]):
        stats[col] = stats[col].astype("int64")
    counts = check_counts(stats,market,total)
    if stocks.observations.sum()!=total["detail_rows"] or set(stocks.symbol.str[2:])!=set(total["focus"]):
        raise ValueError("Missing detailed observations")
    valid = market["quotes"].sum(axis=1)>0
    if valid.sum()>sessions:
        raise ValueError("Unexpected market observations")
    result = dict(source=total["source"],revision=total["revision"],daily_sha256=digest(daily),
                  start=total["start"],end=total["end"],planned=total["planned"],completed=total["completed"],
                  bytes=total["bytes"],symbols=names,days=sessions,detail_symbols=len(stocks),
                  detail_rows=total["detail_rows"],overlap_rows=total["overlap_rows"],
                  valid_0930=int(market["quotes"][:,0].sum()),active_0930=int(market["active"][:,0].sum()),
                  dates_without_valid_0930=int(np.sum(valid & (market["quotes"][:,0]==0))),
                  totals=counts)
    report.mkdir(parents=True,exist_ok=True)
    (report/"minutes.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    stats.groupby(["year","exchange"])[list(counts)].sum().to_csv(report/"minute_years.csv")
    stats.loc[stats.focus!="other"].groupby("focus")[list(counts)].sum().to_csv(report/"minute_core.csv")
    stocks.to_csv(report/"minute_detail.csv",index=False)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--daily",type=Path,default=ROOT.parent/"expanded/daily.parquet")
    parser.add_argument("--report",type=Path,default=REPORT)
    args=parser.parse_args()
    run(args.root,args.daily,args.report)
