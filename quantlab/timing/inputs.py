"""A separate feature clock, fill clock and end-of-day mark for each stock-session."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import duckdb
import pandas as pd
import numpy as np

from ..intraday.ingest import paths, read_state
from ..intraday.sources import digest
from . import DAILY, END, MINUTES, ROOT, CORE

SIGNAL = 600
FILL = 606
LATE = 616


def minute_sql():
    fields = []
    for t in (571, 575, 585, 595, SIGNAL, FILL, LATE):
        fields.append(f"max(close) filter(where minute={t} and sane) * .01 as px{t}")
    for t in (FILL,LATE):
        fields.extend([
            f"max(shares) filter(where minute={t} and sane and flags&1=0) as qty{t}",
            f"max(flags) filter(where minute={t}) as flags{t}",
        ])
    return f"""
    with source as (
        select *, low>0 and open between low and high and close between low and high as sane
        from minutes where minute between 571 and {LATE}
    )
    select substr(symbol,3) as code, date,
        {",".join(fields)},
        countif(minute<={SIGNAL} and sane) as coverage,
        countif(minute<={SIGNAL} and sane and shares>0) as traded,
        max(high) filter(where minute<={SIGNAL} and sane)*.01 as am_high,
        min(low) filter(where minute<={SIGNAL} and sane)*.01 as am_low,
        sum(shares) filter(where minute<={SIGNAL} and sane) as am_vol,
        sum(shares) filter(where minute between 596 and {SIGNAL} and sane) as last_vol,
        sum(shares*sign(close-open)) filter(where minute<={SIGNAL} and sane) as signed_bar_vol,
        sum(shares*close*.01) filter(where minute<={SIGNAL} and sane) as marked_cash,
        sum(pow(ln(high::double/nullif(low,0)),2)) filter(where minute<={SIGNAL} and sane) as range2,
        avg(cast(flags&4>0 as float)) filter(where minute<={SIGNAL}) as rounded,
        avg(cast(flags&2>0 as float)) filter(where minute<={SIGNAL}) as unpriced
    from source group by 1,2
    """


def build(daily=DAILY, minutes=MINUTES, output=ROOT, cohort=None):
    info, _ = read_state(minutes)
    cohorts = json.loads(cohort.read_text(encoding="utf8")) if cohort else {}
    codes = sorted(set(CORE) | {x for v in cohorts.values() for x in v})
    if not set(codes) <= set(info["policy"]["focus"]):
        raise ValueError("Run the minute ingest for all requested symbols first")
    calendar = pd.read_parquet(output/"style.parquet").index
    if calendar.max() != pd.Timestamp(END):
        raise ValueError("Check frozen calendar")
    detailed = paths(minutes, info, "minutes")
    for src in detailed:
        if digest(src) != info["shards"][src.stem]["minutes"]:
            raise ValueError("Detail checksum mismatch")
    with duckdb.connect(config={"threads":2,"memory_limit":"1150MB"}) as db:
        db.execute("set enable_progress_bar=false")
        db.read_parquet([str(p) for p in detailed]).create_view("minutes")
        am = db.execute(minute_sql()).df()
        db.read_parquet([str(f) for f in paths(minutes,info,"days")]).create_view("summary")
        hist = db.execute("""select substr(symbol,3) as code,date,rv_bps,down_rv_bps,early_bps,late_bps,
                 active as minutes_active,observations from summary where substr(symbol,3) in (select unnest(?))""",[codes]).df()
        base = db.execute("""select p.stock_code as code,p.date,p.close,p.high,p.low,p.factor,p.amount,p.circ_mv,
                p.is_st,d.open,d.volume from read_parquet(?) p left join read_parquet(?) d using(stock_code,date)
                where p.stock_code in (select unnest(?)) and p.date<=?""",
                [str(daily/"panel.parquet"),str(daily/"daily.parquet"),codes,END]).df()
    ix = pd.MultiIndex.from_product([codes,calendar], names=["code","date"])
    data = pd.DataFrame(index=ix)
    for f in [base,am,hist]:
        data = data.join(f.set_index(["code","date"]), how="left", validate="one_to_one")
    counts = data.query("code in @codes").groupby(level=0).px600.count()
    if counts.min() < 250:
        raise ValueError(f"Missing minute histories: {counts[counts<250].index.tolist()}")
    # All detail partition digests are pinned independently of the broad market job.
    meta = dict(end=END.isoformat(), names=codes, cohorts=cohorts,
                minute_revision=info["policy"]["revision"],
                files={p.stem:info["shards"][p.stem]["minutes"] for p in detailed},
                daily={name:digest(daily/name) for name in ("panel.parquet","daily.parquet","valuation.parquet")},
                style=digest(output/"style.parquet"))
    for k in data.columns:
        if k != "is_st":
            data[k] = data[k].to_numpy(dtype=float, na_value=np.nan)
    data.to_parquet(output/"sessions.parquet", compression="zstd")
    meta["sessions"] = digest(output/"sessions.parquet")
    (output/"inputs.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n", encoding="utf8")
    print(len(codes), len(data), counts.min(), meta["sessions"], flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--daily",type=Path,default=DAILY)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--cohort",type=Path)
    args=p.parse_args()
    build(args.daily,args.minutes,args.output,args.cohort)
