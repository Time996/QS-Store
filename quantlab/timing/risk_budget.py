"""Exploratory long-only cuts and risk budgets. The selected stock stays the only risky asset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..signal_quality import sharpe
from ..research_review import stationary
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .dual_clock import DualBook
from .dual_train import prepare
from .dual_review import strategies, statistics, match
from .features import risk_scale, outcomes


def threshold_signal(weight, out=.35, back=.50):
    if back<=out:
        raise ValueError("Re-entry must be above the reduction threshold")
    changes = pd.Series(np.where(weight<=out,.1,np.where(weight>=back,.55,np.nan)),index=weight.index)
    return changes.ffill().fillna(.55).where(weight.notna())


def matured_tilt(d,w):
    """Estimate value of an alert from strictly matured, out-of-sample signals."""
    actual=outcomes(d)[5].reindex(w.index)
    sigma=risk_scale(d).reindex(w.index)
    payoff=(actual/sigma/np.sqrt(5)).clip(-3,3)
    buckets=pd.cut(w,[-.01,.20,.35,.50,.65,.80,1.01],labels=False)
    estimates=[]
    for bucket in range(6):
        signal=buckets.eq(bucket)
        num=payoff.where(signal,0.).fillna(0.).shift(6).rolling(756,min_periods=120).sum()
        den=(signal&payoff.notna()).astype(float).shift(6).rolling(756,min_periods=120).sum()
        estimates.append((num/(den+60)).where(signal))
    advantage=pd.concat(estimates,axis=1).sum(axis=1,min_count=1).fillna(0.)
    return (.5+.4*np.tanh(advantage/.20)).ewm(span=5,adjust=False).mean().where(w.notna())


def overlays(d,early,joint):
    raw=early.reindex(d.index)
    split=joint.reindex(d.index)
    avg=(raw+split)*.5
    defensive=threshold_signal(raw)
    scaled=(.14/(risk_scale(d)*np.sqrt(252))).clip(0,.65)
    continuous=((raw-.15)/.35).clip(0,1)*.6
    signals={
        "early":raw,
        "joint_am":split,
        "blend":avg,
        "trim":defensive,
        "continuous_trim":continuous,
        "trim_vol14":np.minimum(continuous,scaled),
        "cap_vol14":np.minimum(avg,scaled),
        "half_budget":avg*.50,
        "mature":matured_tilt(d,raw),
    }
    return pd.DataFrame(signals,index=d.index)


def run(root,minutes,report):
    meta,d,_,raw,g=prepare(root,minutes,PRIMARY)
    del raw
    rules=strategies(d,root,PRIMARY,meta)
    weights=overlays(d,rules["early_robust"][0],rules["joint_am"][0])
    ix=stationary(len(d.loc[FIRST:]),20,1999)
    rows,paths=[],[]
    for name,slices,mult,delay in [("ten",10,1.,6),("one",1,1.,6),("double",10,2.,6),("delay",10,1.,16)]:
        book=DualBook(PRIMARY,d,g,FIRST,minutes=slices,delay=delay)
        for k,series in weights.items():
            goals=(series,np.nan)
            p=book.run(*goals,mult)
            b=match(book,p,goals,mult)
            stats=statistics(p,b,ix if name=="ten" else None)
            stats.update(omit_2024=float(sharpe(p.ret[p.index.year!=2024])),
                         recent=float(sharpe(p.ret[p.index.year>=2025])))
            rows.append(dict(rule=k,scenario=name,**stats))
            if name=="ten":
                paths.append(p.assign(model=k,matched_ret=b.ret))
                print(k, np.round([stats[m] for m in ("sharpe","drawdown","matched","omit_2024","recent")],3),flush=True)
    pd.DataFrame(rows).to_csv(report/"risk_budget.csv",index=False,float_format="%.8f")
    pd.concat(paths).to_parquet(root/"risk_paths.parquet")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    run(a.root,a.minutes,a.report)
