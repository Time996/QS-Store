"""Sensitivity of one historical failed-high response to the exact trigger and its duration."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from ..signal_quality import sharpe
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import reference, policies
from .dual_clock import DualBook
from .dual_train import prepare
from .evaluate import drawdown
from .price_events import classify
from .train import YEARS


def starts(d,window):
    phase = classify(d,high_window=window)
    return phase.eq("failed_high").fillna(False) & phase.shift().fillna("missing").ne("failed_high")


def response(base,events,n,scale=1.):
    if not base.index.isin(events.index).all() or not 0 < scale <= 1 or n<=0:
        raise ValueError("Invalid response")
    active = events.astype(float).rolling(n,min_periods=1).max().reindex(base.index)
    return base * (1.-.8*active) * scale


def dependence(book,base,events,span):
    """Drop triggers one by one. Keep every other trigger and let all subsequent inventory evolve."""
    normal = book.run(base,np.nan)
    full = book.run(response(base,events,span),np.nan)
    ref,main = float(sharpe(normal.ret)),float(sharpe(full.ret))
    impacts = []
    for dt in events.index[events]:
        i = events.index.get_loc(dt)
        if not len(events.index[i:i+span].intersection(book.index)):
            continue
        mask = events.copy()
        mask.loc[dt] = False
        altered = book.run(response(base,mask,span),np.nan)
        impacts.append(dict(when=dt,year=dt.year,with_all=main,reference=ref,
                            removed=float(sharpe(altered.ret)),nav_diff=full.nav.iloc[-1]-altered.nav.iloc[-1]))
    return pd.DataFrame(impacts)


def run(root,minutes,report):
    meta,d,_,raw,grid = prepare(root,minutes,PRIMARY)
    del raw
    dates = d.index[d.index.year>=min(YEARS)]
    gate = policies(reference(root,meta,dates).rename("signal").to_frame(),d).signal_trim
    book = DualBook(PRIMARY,d,grid,FIRST,minutes=10)
    rows = []
    for window in (20,55,110):
        events = starts(d,window)
        for span in (1,5,10):
            for size in ((1.,.6,.5) if window==55 and span==5 else (1.,)):
                p = book.run(response(gate,events,span,size),np.nan)
                baseline = book.run(gate*size,np.nan)
                row = dict(window=window,duration=span,size=size,triggers=int(events.loc[FIRST:].sum()),
                           net=p.nav.iloc[-1]-1,sharpe=float(sharpe(p.ret)),baseline=float(sharpe(baseline.ret)),
                           drawdown=drawdown(p.ret),exposure=p.exposure.mean(),turnover=p.turnover.sum(),
                           recent=float(sharpe(p.ret[p.index.year>=2025])),
                           ex_2024=float(sharpe(p.ret[p.index.year!=2024])))
                rows.append(row)
    impact = dependence(book,gate,starts(d,55),5)
    impact["contribution"] = impact.with_all-impact.removed
    summary = impact.groupby("year").agg(n=("removed","size"),improved=("contribution",lambda x:(x>1e-8).sum()),
                 unchanged=("contribution",lambda x:(x.abs()<1e-8).sum()),minimum=("removed","min"),
                 maximum=("removed","max"),median=("removed","median"),baseline=("reference","first"),
                 full=("with_all","first"))
    # This is an intentionally adverse diagnostic. Future contributions can never choose live events.
    ordered = impact.sort_values("contribution",ascending=False)
    drops = []
    for count in (1,3,5,10):
        events = starts(d,55)
        events.loc[ordered.when.iloc[:count]] = False
        p = book.run(response(gate,events,5),np.nan)
        drops.append(dict(omitted=count,sharpe=float(sharpe(p.ret)),drawdown=drawdown(p.ret),
                          net=p.nav.iloc[-1]-1,relative=float(sharpe(p.ret))-impact.reference.iloc[0]))
    report.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(drops).to_csv(report/"reversal_concentration.csv",index=False,float_format="%.8f")
    cases = pd.DataFrame(rows)
    cases.to_csv(report/"reversal_stress.csv",index=False,float_format="%.8f")
    summary.to_csv(report/"reversal_leave_one.csv",float_format="%.8f")
    print(cases[["window","duration","size","sharpe","drawdown","recent","ex_2024"]])
    print(summary.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    args=p.parse_args()
    run(args.root,args.minutes,args.report)
