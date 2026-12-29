"""Paired attribution of signal clock, afternoon access and execution duration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import sharpe
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .dual_clock import DualBook
from .dual_train import ARCHITECTURES, YEARS, prepare, contract
from .evaluate import drawdown


def strategies(d,root,code,meta):
    folder=root/"dual"/code
    if json.loads((folder/"contract.json").read_text(encoding="utf8"))!=contract(meta,code):
        raise ValueError("Unexpected model version")
    index=d.index[d.index.year>=min(YEARS)]
    previous=pd.read_parquet(root/"neural"/code/"policy.parquet").target_robust
    out={"half":(.5,np.nan),"early_robust":(previous,np.nan)}
    for key in ARCHITECTURES:
        raw=pd.concat([pd.read_parquet(folder/f"{key}_{year}.parquet") for year in YEARS])
        if not raw.index.equals(index) or not raw.last_label.lt(raw.index).all():
            raise ValueError("Missing, overlapping or future predictions")
        smoothed=raw[["am","pm"]].ewm(span=5,adjust=False).mean()
        out[key+"_am"]=(smoothed.am,np.nan)
        out[key+"_pm"]=(np.nan,smoothed.pm)
        out[key]=(smoothed.am,smoothed.pm)
        if key=="joint":
            out["hybrid"]=(previous,smoothed.pm)
    return out


def match(book,p,goals,multiplier):
    """Post-hoc comparison with an exposure target for each enabled clock."""
    names=["am_exposure","pm_exposure"]
    wanted=p[names].mean().to_numpy()
    level=wanted.copy()
    off=np.array([np.ndim(x)==0 and pd.isna(x) for x in goals])
    best,error=None,np.inf
    for _ in range(4):
        counter=book.run(*np.where(off,np.nan,level),multiplier)
        diff=wanted-counter[names].mean().to_numpy()
        dist=np.abs(diff).max()
        if dist<error:
            best,error=counter,dist
        if error<.003:
            break
        if off.any():
            diff[:]=diff.mean()
        level=np.clip(level+diff,0.,1.)
    return best


def statistics(p,b,ix=None):
    if not p.index.equals(b.index):
        raise ValueError("Calendar mismatch")
    orders=sum((p[t+"_order"]!=0).sum() for t in ["am","pm"])
    unfinished=sum((p[t+"_order"]!=p[t+"_fill"]).sum() for t in ["am","pm"])
    x=dict(days=len(p),net=np.prod(1+p.ret)-1,sharpe=float(sharpe(p.ret)),matched=float(sharpe(b.ret)),
           delta=float(sharpe(p.ret)-sharpe(b.ret)),drawdown=drawdown(p.ret),exposure=p.exposure.mean(),
           am_exposure=p.am_exposure.mean(),pm_exposure=p.pm_exposure.mean(),am_match=b.am_exposure.mean(),
           pm_match=b.pm_exposure.mean(),fees=p.fee.sum(),orders=int(orders),unfinished=int(unfinished),
           fills=p.fills.sum(),locked_days=int(p.locked.gt(0).sum()),am_buys=int(p.am_fill.gt(0).sum()),
           am_sales=int(p.am_fill.lt(0).sum()),pm_buys=int(p.pm_fill.gt(0).sum()),pm_sales=int(p.pm_fill.lt(0).sum()),
           turnover=p.turnover.sum())
    if ix is not None:
        boot=sharpe(p.ret.to_numpy()[ix])-sharpe(b.ret.to_numpy()[ix])
        x["lo"],x["hi"]=np.quantile(boot,[.025,.975])
    return x


def review(root,minutes,report,code=PRIMARY):
    meta,d,_,raw,g=prepare(root,minutes,code)
    del raw
    targets=strategies(d,root,code,meta)
    ix=stationary(len(d.loc[FIRST:]),20,1999)
    summary, annual, paths=[],[],[]
    for scenario,n,delay,cost in [("one",1,6,1.),("ten",10,6,1.),("double",10,6,2.),("delay",10,16,1.)]:
        book=DualBook(code,d,g,FIRST,minutes=n,delay=delay)
        for name,goals in targets.items():
            if scenario in ("double","delay") and name not in ("early_robust","joint","hybrid","direction"):
                continue
            path=book.run(*goals,cost)
            base=match(book,path,goals,cost)
            summary.append(dict(model=name,scenario=scenario,**statistics(path,base,ix if scenario in ("one","ten") else None)))
            paths.append(path.assign(model=name,scenario=scenario,matched_ret=base.ret))
            if scenario in ("one","ten"):
                for year,p in path.groupby(path.index.year):
                    annual.append(dict(model=name,scenario=scenario,year=year,**statistics(p,base.loc[p.index])))
            print(scenario,name,round(summary[-1]["sharpe"],3),round(summary[-1]["drawdown"],3),flush=True)
    path_table=pd.concat(paths)
    path_table.to_parquet(root/"dual"/code/"paths.parquet")
    report.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(annual).to_csv(report/"dual_annual.csv",index=False,float_format="%.8f")
    pd.DataFrame(summary).to_csv(report/"dual_scores.csv",index=False,float_format="%.8f")
    comparisons=[]
    for scenario in ("one","ten"):
        table=path_table[path_table.scenario.eq(scenario)].pivot(columns="model",values="ret")
        for model,baseline in [("joint","early_robust"),("joint","joint_am"),("joint","direction"),("hybrid","early_robust")]:
            x,y=table[model],table[baseline]
            delta=sharpe(x.to_numpy()[ix])-sharpe(y.to_numpy()[ix])
            lo,hi=np.quantile(delta,[.025,.975])
            comparisons.append(dict(scenario=scenario,model=model,baseline=baseline,delta=float(sharpe(x)-sharpe(y)),lo=lo,hi=hi))
    pd.DataFrame(comparisons).to_csv(report/"dual_paired.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--code",default=PRIMARY)
    args=p.parse_args()
    review(args.root,args.minutes,args.report,args.code)
