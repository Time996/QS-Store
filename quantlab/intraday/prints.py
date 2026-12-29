"""Rebuild strictly clocked bars from local 002130 trades and audit vendor minute boundaries."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from ..public_sample import TRADES
from . import ROOT, END, START
from .audit import REPORT
from .grid import CLOCK
from .ingest import read_state
from .sources import digest, TRADE_CALENDAR
from .store import load

TICKER = "002130"
SYMBOL = "SZ"+TICKER
OUTPUT = ROOT.parent/"prints"
COLUMNS = ["ticker","time_s","tran_id","price_x10000","volume","side"]


def minutes(seconds):
    """Exclude a boundary second from the just-ended minute. Include the two exchange stops."""
    t = np.asarray(seconds,dtype=np.int64)
    if np.any(~((t==33900)|((t>=34200)&(t<=41400))|((t>=46800)&(t<=54000)))):
        raise ValueError("Unexpected trade time")
    return np.select([t==33900,t==41400,t==54000],[570,690,900],default=t//60+1)


def rebuild(f, day):
    if (not START <= day <= END or f.empty or not f.ticker.eq(TICKER).all() or f.tran_id.duplicated().any()
            or not f.time_s.is_monotonic_increasing or f[COLUMNS].isna().any().any()
            or not f.side.isin(["B","S"]).all() or (f.volume<=0).any()
            or (f.price_x10000<=0).any() or (f.price_x10000%100!=0).any()):
        raise ValueError("Unexpected trade keys, units or chronology")
    t = f.time_s.to_numpy()
    ids = f.tran_id.to_numpy()
    if np.any((t[1:]==t[:-1])&(ids[1:]<=ids[:-1])):
        raise ValueError("Ambiguous intra-second order")
    p = f.price_x10000.to_numpy(dtype=np.int64)//100
    v = f.volume.to_numpy(dtype=np.int64)
    bars = pd.DataFrame(dict(minute=minutes(t),px=p,shares=v,value_fen=p*v,
                             b_shares=np.where(f.side.eq("B"),v,0))).groupby("minute",sort=True)
    out = bars.agg(open=("px","first"),high=("px","max"),low=("px","min"),close=("px","last"),
                   shares=("shares","sum"),value_fen=("value_fen","sum"),prints=("shares","size"),
                   b_shares=("b_shares","sum")).reindex(CLOCK,fill_value=0)
    out.index.name = "minute"
    out["symbol"],out["date"] = SYMBOL,day
    out["flags"] = ((out.shares==0).astype(int) + 8*(out.index==570) + 64*(out.index>=897)).astype("uint8")
    out["vwap"] = out.value_fen/100./out.shares.replace(0,np.nan)
    if out.shares.sum()!=v.sum() or out.prints.sum()!=len(f):
        raise ArithmeticError("Trade reconciliation failed")
    return out.reset_index()


def timing(source, f, built):
    """Cumulative-volume brackets are diagnostics. Rounding prevents identifying precise latency."""
    v = np.r_[0,f.volume.to_numpy(dtype=np.int64).cumsum()]
    t = f.time_s.to_numpy()
    bars = source.set_index("minute").sort_index()
    w = built.set_index("minute").reindex(bars.index)
    cutoff = bars.index.to_numpy(dtype=np.int64)*60
    s = bars.shares.cumsum().to_numpy()
    before = v[np.searchsorted(t,cutoff,"left")]
    through = v[np.searchsorted(t,cutoff,"right")]
    result = pd.DataFrame({
        "earlier_volume":s<before,"later_volume":s>through,"bracketed":(s>=before)&(s<=through),
        "rounded":(bars["flags"]&4)>0,"price_comparable":(w.shares>0)&(bars.shares>0),
        "equal_close":(w.shares>0)&(bars.shares>0)&(bars.close==w.close),
        "equal_volume":bars.shares==w.shares,"absolute_volume_error":(bars.shares-w.shares).abs(),
        "abs_close_bp":((bars.close/w.close.replace(0,np.nan)-1).abs()*10000).where(bars.shares>0),
        "abs_vwap_bp":((bars.close/(100*w.vwap)-1).abs()*10000).where(bars.shares>0),
    },index=bars.index)
    result["date"]=source.date.iloc[0]
    return result.reset_index()


def summarize(x):
    rows = []
    for name,sub in [("all",x),("unrounded",x.loc[~x["rounded"]]),("rounded",x.loc[x["rounded"]])]:
        for label,lo,hi in [("open",570,570),("signal",600,600),("first_fill",606,606),
                            ("execution",606,615),("afternoon",870,870),("close",900,900)]:
            q = sub.loc[sub.minute.between(lo,hi)]
            if len(q):
                rows.append(dict(sample=name,clock=label,observations=len(q),earlier_volume=q.earlier_volume.sum(),
                                 bracketed=q.bracketed.sum(),later_volume=q.later_volume.sum(),
                                 price_comparable=q.price_comparable.sum(),equal_close=q.equal_close.sum(),
                                 equal_volume=q.equal_volume.sum(),median_volume_error=q.absolute_volume_error.median(),
                                 median_close_bp=q.abs_close_bp.median(),p95_close_bp=q.abs_close_bp.quantile(.95),
                                 median_vwap_bp=q.abs_vwap_bp.median(),p95_vwap_bp=q.abs_vwap_bp.quantile(.95)))
    return pd.DataFrame(rows)


def run(root, ticks, calendar, output, report):
    if digest(calendar)!=TRADE_CALENDAR.sha:
        raise ValueError("Wrong trade calendar")
    days = pd.read_parquet(calendar,filters=[("trade_date","<=",END.isoformat()),("ticker","==",TICKER)])
    if days.empty or days.trade_date.duplicated().any():
        raise ValueError("Bad source manifest")
    info,_ = read_state(root)
    for key,entry in info["shards"].items():
        if "minutes" in entry and digest(root/"minutes"/(key+".parquet"))!=entry["minutes"]:
            raise ValueError("Minute file changed")
    raw = load(root,info,"minutes",SYMBOL,date.fromisoformat(days.trade_date.min()),END)
    frames = {s:x for s,x in raw.groupby("date")}
    details,stats,receipts = [],[],{}
    for row in days.sort_values("trade_date").itertuples():
        d = date.fromisoformat(row.trade_date)
        path = ticks/(row.trade_date+".parquet")
        f = pd.read_parquet(path,columns=COLUMNS)
        if len(f)!=row.row_count or f.time_s.min()!=row.min_time_s or f.time_s.max()!=row.max_time_s:
            raise ValueError("Trade calendar mismatch")
        receipts[row.trade_date] = digest(path)
        b = rebuild(f,d)
        details.append(b)
        stats.append(timing(frames[d],f,b))
    bars = pd.concat(details,ignore_index=True)
    grouped = summarize(pd.concat(stats,ignore_index=True))
    output.mkdir(exist_ok=True,parents=True)
    report.mkdir(exist_ok=True,parents=True)
    path = output/"strict_bars.parquet"
    bars.to_parquet(path,index=False)
    record = dict(symbol=SYMBOL,extract_revision=TRADES.rsplit("/",1)[1],calendar_revision=TRADE_CALENDAR.revision,
                  minutes=info["policy"]["revision"],
                  cutoff=END.isoformat(),days=len(days),records=int(bars.prints.sum()),
                  first=days.trade_date.min(),last=days.trade_date.max(),result=digest(path),
                  code=digest(Path(__file__)),files=receipts)
    path.with_suffix(".json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    public = {k:v for k,v in record.items() if k not in ("files","result")}
    (report/"prints.json").write_text(json.dumps(public,indent=2)+"\n",encoding="utf8")
    grouped.to_csv(report/"print_clock.csv",index=False,float_format="%.6f")
    print(grouped.query("sample == 'all'").to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--ticks",type=Path,default=ROOT.parent/"public"/TICKER)
    p.add_argument("--calendar",type=Path,default=OUTPUT/"calendar.parquet")
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--report",type=Path,default=REPORT)
    args=p.parse_args()
    run(args.root,args.ticks,args.calendar,args.output,args.report)
