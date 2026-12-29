"""Isolate vendor timing, raw trade VWAP and re-training on strictly truncated 10:00 bars."""

from __future__ import annotations

from pathlib import Path
import argparse
import json

import duckdb
import numpy as np
import pandas as pd
import torch

from ..intraday import prints
from ..intraday.grid import CLOCK
from ..intraday.sources import TRADE_CALENDAR, digest
from ..research_review import stationary
from ..signal_quality import sharpe
from . import END, FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import reference, policies
from .deep_validate import walk_policy
from .dual_clock import AM, DualBook, MinuteGrid
from .dual_train import prepare
from .dual_review import statistics, match
from .execution import tradable
from .inputs import minute_sql
from .risk_budget import threshold_signal
from .train import YEARS


def source(output, revision):
    file = output/"strict_bars.parquet"
    log = json.loads(file.with_suffix(".json").read_text(encoding="utf8"))
    if (log["calendar_revision"] != TRADE_CALENDAR.revision
            or log["extract_revision"] != prints.TRADES.rsplit("/",1)[1] or log["minutes"] != revision
            or log["code"] != digest(Path(prints.__file__)) or log["result"] != digest(file)
            or log["cutoff"] != END.isoformat() or log["symbol"] != "SZ"+PRIMARY):
        raise ValueError("Trade provenance mismatch")
    f = pd.read_parquet(file)
    f["date"] = pd.to_datetime(f.date)
    if (f.date.max()>pd.Timestamp(END) or f.date.nunique()!=log["days"] or f.prints.sum()!=log["records"]
            or not f.symbol.eq("SZ"+PRIMARY).all() or f.duplicated(["date","minute"]).any()
            or not f.minute.isin(CLOCK).all() or len(f)!=log["days"]*len(CLOCK)):
        raise ValueError("Unexpected trade coverage")
    return f


def replace_morning(d, raw, bars):
    """Replace only the morning tape and 10:06 label prices. Keep lagged daily inputs identical."""
    dates = pd.DatetimeIndex(bars.date.unique()).sort_values()
    if not dates.isin(d.index).all():
        raise ValueError("Unknown trade day")
    with duckdb.connect(config={"threads":1}) as db:
        db.register("minutes",bars)
        update = db.execute(minute_sql()).df().drop(columns="code").set_index("date").sort_index()
    if not update.index.equals(dates) or not update.columns.isin(d.columns).all():
        raise ValueError("Morning clock mismatch")
    out = d.copy()
    out.loc[dates,update.columns] = update.to_numpy(dtype=float,na_value=np.nan)
    before = raw[raw.minute.between(571,600)].copy()
    before["date"] = pd.to_datetime(before.date)
    early = bars[bars.minute.between(571,600)]
    merged = pd.concat([before.loc[~before.date.isin(dates)],early[before.columns]],ignore_index=True)
    return out,merged.sort_values(["date","minute"])


def substitute_grid(grid, bars, strict_signal):
    """First child spans [10:05:00, 10:06:00). The order already exists before this window."""
    p,q,a,h,l = (v.copy() for v in (grid.price,grid.quantity,grid.flag,grid.high,grid.low))
    if strict_signal:
        x = bars.loc[bars.minute.eq(600)]
        i = grid.dates.get_indexer(x.date)
        if (i<0).any():
            raise ValueError("Unknown signal date")
        p[i,AM] = (x.close/100.).where(x.shares>0)
        q[i,AM] = x.shares
        a[i,AM] = x["flags"]
        h[i,AM],l[i,AM] = x.high/100.,x.low/100.
    x = bars.loc[bars.minute.between(606,625)]
    i = grid.dates.get_indexer(x.date)
    j = np.searchsorted(CLOCK,x.minute.to_numpy())
    if (i<0).any() or not np.array_equal(CLOCK[j],x.minute):
        raise ValueError("Invalid execution date or minute")
    p[i,j],q[i,j],a[i,j] = x.vwap,x.shares,x["flags"]
    h[i,j],l[i,j] = x.high/100.,x.low/100.
    return MinuteGrid(p,q,a,h,l,grid.dates)


def run(root,minutes,output,report):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,d,market,raw,g = prepare(root,minutes,PRIMARY)
    dates = d.index[d.index.year>=min(YEARS)]
    bars = source(output,meta["minute_revision"])
    original = policies(reference(root,meta,dates).rename("network").to_frame(),d)
    adjusted,tape = replace_morning(d,raw,bars)
    del raw
    strict, missing = walk_policy(adjusted,market,tape,FIRST,END.isoformat())
    if missing:
        raise ValueError("Partial strict model")
    strict = strict.reindex(dates).where(tradable(adjusted).reindex(dates))
    strict_targets = pd.DataFrame({"network":strict,"network_trim":threshold_signal(strict)})
    first = bars.date.min()
    for name in original:
        np.testing.assert_allclose(original.loc[dates<first,name],strict_targets.loc[dates<first,name],
                                   equal_nan=True,atol=1e-7)
    records,paths = [],[]
    obs = pd.DatetimeIndex(bars.date.unique()).sort_values()
    ix = stationary(len(d.loc[FIRST:]),20,1999)
    for name in original:
        base = original[name]
        for scenario, daily, grid, target, mult, delay in [
            ("vendor",d,g,base,1.,6),
            ("vwap",d,substitute_grid(g,bars,False),base,1.,6),
            ("strict",adjusted,substitute_grid(g,bars,True),strict_targets[name],1.,6),
            ("strict_double",adjusted,substitute_grid(g,bars,True),strict_targets[name],2.,6),
            ("strict_delay",adjusted,substitute_grid(g,bars,True),strict_targets[name],1.,16),
        ]:
            book = DualBook(PRIMARY,daily,grid,FIRST,minutes=10,delay=delay)
            path = book.run(target,np.nan,mult)
            control = match(book,path,(target,np.nan),mult)
            if scenario=="vendor":
                vendor = path
            if mult==1. and delay==6 and scenario!="vendor":
                np.testing.assert_allclose(vendor.loc[vendor.index<first,"nav"],path.loc[path.index<first,"nav"])
            delta = (target.loc[obs]-base.loc[obs]).abs()
            row = statistics(path,control,ix if scenario=="strict" else None)
            records.append(dict(model=name,scenario=scenario,**row,
                                recent=float(sharpe(path.ret[path.index.year>=2025])),
                                tick_days=len(obs),live_signals=int(target.loc[obs].notna().sum()),
                                target_gap=delta.mean(),target_change_4pp=int(delta.gt(.04).sum()),
                                traded_days=int(path.loc[obs,"am_fill"].ne(0).sum()),
                                fill_changed=int((vendor.loc[obs,"am_fill"]!=path.loc[obs,"am_fill"]).sum()),
                                nav_relative=path.nav.iloc[-1]/vendor.nav.iloc[-1]-1))
            paths.append(path.assign(model=name,scenario=scenario))
    report.mkdir(parents=True,exist_ok=True)
    f = pd.DataFrame(records)
    f.to_csv(report/"print_replay.csv",index=False,float_format="%.8f")
    pd.concat(paths).to_parquet(root/"print_paths.parquet")
    strict_targets.to_parquet(root/"strict_targets.parquet")
    print(f[["model","scenario","sharpe","drawdown","target_gap","target_change_4pp","traded_days",
             "fill_changed","nav_relative"]].to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--output",type=Path,default=prints.OUTPUT)
    p.add_argument("--report",type=Path,default=REPORT)
    args = p.parse_args()
    run(args.root,args.minutes,args.output,args.report)
