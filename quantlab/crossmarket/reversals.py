"""Short reversal, skipped-month momentum and public filing dates in Chinese equities."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday.sources import Object, digest, fetch
from ..research_review import stationary
from . import DAILY, END, FIRST, REPORT, ROOT
from .ranks import sections
from .source import Market


INPUT = Object("qinglengfengbao/ashare-market-base","9000debd4042a5438a97e1b3a323156407213b55",
               "base/fundamentals.parquet",28701900,
               "261a3b748c8389afa280300fb77cae6b336c96cace57a7fb5e32b0516c18ca64")
# A t signal sees the close at t-1. A skipped month ends 20 sessions earlier.
LOOKBACK = {"short1":(1,0), "short5":(5,0), "short20":(20,0),
            "skip63":(63,20), "skip126":(126,20), "skip252":(252,20)}


def filings(path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        fetch(INPUT,path)
    if digest(path)!=INPUT.sha:
        raise ValueError("Unexpected release source")
    f=pd.read_parquet(path,columns=["stock_code","stat_date","pub_date"])
    for key in ("stat_date","pub_date"):
        f[key]=pd.to_datetime(f[key],format="%Y-%m-%d")
    if (f.isna().any().any() or (f.pub_date<=f.stat_date).any() or
            f.duplicated(["stock_code","stat_date"]).any()):
        raise ValueError("Ambiguous earnings clock")
    return f[f.pub_date<=pd.Timestamp(END)].copy()


def ages(m,rows):
    """Day one is the first market session *after* publication. No future-membership mask."""
    names="SZ"+rows.stock_code
    sh=rows.stock_code.str.startswith("6")
    names.loc[sh]="SH"+rows.stock_code[sh]
    j=m.symbols.get_indexer(names)
    t=m.dates.searchsorted(rows.pub_date,side="right")
    valid=(j>=0)&(t<len(m.dates))
    clock=np.full(m.shape,-1,dtype=np.int16)
    if m.shape[0]>=np.iinfo(np.int16).max:
        raise ValueError("Overlong clock")
    clock[t[valid],j[valid]]=t[valid]
    np.maximum.accumulate(clock,axis=0,out=clock)
    count=int(valid.sum())
    days=np.arange(len(m.dates),dtype=np.int16)[:,None]+1
    age=np.where(clock>=0,days-clock,-1)
    if (age==0).any():
        raise ArithmeticError("Announcement aligned too early")
    return age,count


def returns(m,t,j):
    if t<=max(x[0] for x in LOOKBACK.values()):
        raise ValueError("Insufficient calendar")
    def close(n):
        return m.close[t-n-1,j].astype(float)*m.factor[t-n-1,j].astype(float)
    px={k:close(k) for pair in LOOKBACK.values() for k in pair}
    return {name:px[near]/px[far]-1 for name,(far,near) in LOOKBACK.items()}


def ordered(x):
    valid=np.isfinite(x)
    pct=np.full(len(x),np.nan)
    if valid.any():
        pct[valid]=(pd.Series(x[valid]).rank(method="average").to_numpy()-.5)/valid.sum()
    return pct


def spread(values,response,adjusted,mask,direction):
    """Compare tails within each group, retaining ties. Do not assume a short is executable."""
    keep=mask & np.isfinite(values) & np.isfinite(response) & np.isfinite(adjusted)
    if keep.sum()<25:
        return None
    q=ordered(direction*values[keep])
    high,low=q>=.8,q<.2
    if min(high.sum(),low.sum())<4:
        return None
    y,z=response[keep],adjusted[keep]
    return dict(n=int(keep.sum()),n_high=int(high.sum()),n_low=int(low.sum()),
                high=y[high].mean()-y.mean(),low=y[low].mean()-y.mean(),
                spread=y[high].mean()-y[low].mean(),neutral=z[high].mean()-z[low].mean())


def activity(m,t,j):
    if t<20:
        raise ValueError("Insufficient turnover history")
    history=m.turn[t-20:t,j].astype(float)
    seen=np.isfinite(history).sum(axis=0)
    return ordered(np.nansum(history,axis=0)/np.where(seen>=15,seen,np.nan))


def examine(m, data, age, horizon=20):
    weeks=~m.dates.to_period("W-FRI").duplicated()
    calc=data.loc[(data.t>=m.dates.searchsorted(FIRST)) & weeks[data.t] & (data.t+horizon<len(m.dates))]
    rows,coverage=[],[]
    for sl in sections(calc.t.to_numpy()):
        d=calc.iloc[sl]
        t=int(d.t.iloc[0])
        j=d.sid.to_numpy(dtype=int)
        stamp=m.dates[t]
        x=returns(m,t,j)
        y=d[f"r{horizon}"].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Missing outcome in a mature window")
        groups=(ordered(d["size"].to_numpy())*5).astype(int)*5+(ordered(d.adv.to_numpy())*5).astype(int)
        adj=y-np.bincount(groups,weights=y)[groups]/np.bincount(groups)[groups]
        churn=activity(m,t,j)
        prior=age[t,j]
        all_names=np.ones(len(j),dtype=bool)
        recent=(prior>=1)&(prior<=5)
        subgroups=dict(all=all_names,post5=recent,other5=prior>5,
                       post20=(prior>=1)&(prior<=20),other20=prior>20,
                       high_turn=churn>=.8,low_turn=churn<.2)
        coverage.append(dict(date=stamp,universe=len(j),seen=(prior>=1).sum(),after5=recent.sum(),
                             after20=subgroups["post20"].sum(),valid_turn=np.isfinite(churn).sum()))
        for lag,v in x.items():
            short=lag.startswith("short")
            for group,idx in subgroups.items():
                if lag not in ("short1","short5","short20") and group!="all":
                    continue
                result=spread(v,y,adj,idx,-1 if short else 1)
                if result:
                    rows.append(dict(date=stamp,lag=lag,group=group,horizon=horizon,**result))
    return pd.DataFrame(rows),pd.DataFrame(coverage)


def daily_differences(panel, measure):
    wide=panel.pivot(index="date",columns=["lag","group"],values=measure)
    series={key:wide[key,"all"] for key in LOOKBACK}
    for key in ("short1","short5","short20"):
        for label,a,b in (("filing5","post5","other5"),("filing20","post20","other20"),
                          ("turnover","high_turn","low_turn")):
            series[key+"_"+label]=wide[key,a]-wide[key,b]
    return pd.DataFrame(series,index=wide.index)


def inference(panel, trials=2999):
    """Simultaneous bands over every window, label horizon and adjustment."""
    tables=[]
    for horizon,part in panel.groupby("horizon"):
        for measure in ("spread","neutral"):
            x=daily_differences(part,measure)
            x.columns=pd.MultiIndex.from_product([[horizon],[measure],x.columns])
            tables.append(x)
    wide=pd.concat(tables,axis=1).sort_index()
    ix=stationary(len(wide),13,repetitions=trials)
    boot,meta=[],[]
    for (h,measure,key),s in wide.items():
        samples=s.to_numpy()[ix]
        if s.count()<20:
            raise ValueError("Too few paired clocks")
        boot.append(np.nanmean(samples,axis=1))
        meta.append(dict(horizon=h,measure=measure,test=key,weeks=s.count(),mean=s.mean(),
                         positive=(s.dropna()>0).mean(),recent=s[wide.index.year>=2025].mean(),
                         without_2024=s[wide.index.year!=2024].mean()))
    estimates=pd.DataFrame(meta)
    x=np.asarray(boot).T
    delta=estimates["mean"].to_numpy()
    sd=x.std(axis=0,ddof=1)
    if not ((sd>0).all() and np.isfinite(x).all()):
        raise ValueError("Invalid bootstrap")
    score=np.abs((x-delta)/sd).max(axis=1)
    width=np.quantile(score,.95)*sd
    estimates["lo"],estimates["hi"]=np.quantile(x,[.025,.975],axis=0)
    estimates["sim_lo"],estimates["sim_hi"]=delta-width,delta+width
    estimates["adjusted_p"]=[(1+(score>=abs(v)).sum())/(trials+1) for v in delta/sd]
    return estimates


def run(root,path,report):
    m=Market(root)
    f=filings(path)
    age,valid=ages(m,f)
    data=pd.read_parquet(root/"scored.parquet",columns=["t","sid","size","adv","r5","r20"])
    if data.duplicated(["t","sid"]).any() or not np.isfinite(data[["size","adv"]]).all().all():
        raise ValueError("Duplicate score rows or incomplete controls")
    panels=[]
    for h in (5,20):
        part,coverage=examine(m,data,age,h)
        panels.append(part)
    detail=pd.concat(panels,ignore_index=True)
    summary=inference(detail)
    detail.to_parquet(root/"reversal_effects.parquet",index=False)
    bygroup=detail.groupby(["lag","group","horizon"]).agg(
        weeks=("date","size"),avg_stocks=("n","mean"),high=("high","mean"),low=("low","mean"),
        spread=("spread","mean"),neutral=("neutral","mean")).reset_index()
    annual=detail.groupby(["lag","group","horizon",detail.date.dt.year]).agg(
        weeks=("spread","size"),spread=("spread","mean"),neutral=("neutral","mean")).reset_index()
    cov=coverage.groupby(coverage.date.dt.year).sum(numeric_only=True).reset_index()
    report.mkdir(exist_ok=True,parents=True)
    for name,frame in (("tests",summary),("annual",annual),("groups",bygroup),("coverage",cov)):
        frame.to_csv(report/("reversal_"+name+".csv"), index=False,float_format="%.9f")
    print("source",len(f),valid,f.stock_code.nunique(),"screen",len(coverage))
    print(summary.query("horizon==20 and measure=='spread'")[["test","weeks","mean","lo","hi",
          "adjusted_p","recent"]].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--filings",type=Path,default=DAILY/"fundamentals.parquet")
    a=p.parse_args()
    run(a.root,a.filings,a.report)
