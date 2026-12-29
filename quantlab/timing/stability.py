"""Report weak periods, label coverage and leave-one-year-out dependence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import FIRST, PRIMARY, REPORT, ROOT
from .evaluate import read_data, drawdown
from .features import outcomes
from ..signal_quality import sharpe
from ..research_review import stationary


def omit(paths):
    results=[]
    for model,g in paths.groupby("model"):
        if g.index.has_duplicates or not g.index.is_monotonic_increasing:
            raise ValueError("Invalid ledger dates")
        for year in np.unique(g.index.year):
            keep = g.index.year != year
            r,b=g.ret[keep],g.matched_ret[keep]
            results.append(dict(model=model,omit=year,days=len(r),sharpe=float(sharpe(r)),matched=float(sharpe(b)),
                                delta=float(sharpe(r)-sharpe(b))))
    return pd.DataFrame(results)


def calls(weights, y):
    """Direction implied by planned inventory. No fill filter, labels only in evaluation."""
    rows=[]
    ix=stationary(len(weights),20,1999)
    labels=y.reindex(weights.index)
    for model,target in weights.items():
        for side,direction in (("buy",1),("reduce",-1)):
            signal=(target-.5)*direction >= .15-1e-9
            ok=signal & labels.notna()
            correct=(labels*direction>0)&ok
            n=ok.to_numpy()[ix].sum(axis=1)
            successes=correct.to_numpy()[ix].sum(axis=1)
            bounds=np.quantile(successes[n>0]/n[n>0],[.025,.975]) if np.any(n>0) else [np.nan]*2
            slots=[]
            for offset in range(5):
                pick=ok.iloc[offset::5]
                if pick.sum():
                    slots.append(correct.iloc[offset::5].sum()/pick.sum())
            rows.append(dict(model=model,side=side,calls=int(signal.sum()),coverage=signal.mean(),settled=int(ok.sum()),
                             hits=int(correct.sum()),accuracy=correct.sum()/ok.sum() if ok.sum() else np.nan,
                             unconditional=(labels.dropna()*direction>0).mean(),lo=bounds[0],hi=bounds[1],
                             first_offset_min=min(slots,default=np.nan),first_offset_max=max(slots,default=np.nan),
                             mean_signed_bp=1e4*labels[ok].mean()*direction))
    return pd.DataFrame(rows)


def recent(paths):
    """Year-start or contiguous multi-year slices of a previously carried inventory."""
    frames=[]
    for k, g in paths.groupby("model"):
        for start,end in ((2020,2021),(2022,2023),(2024,2025),(2026,2026),(2025,2026),(2020,2023)):
            cut=g[g.index.year.isin(range(start,end+1))]
            if not len(cut):
                continue
            frames.append(dict(model=k,first=start,last=end,days=len(cut),sharpe=float(sharpe(cut.ret)),
                               matched=float(sharpe(cut.matched_ret)),drawdown=drawdown(cut.ret),
                               net=np.prod(1+cut.ret)-1,exposure=cut.exposure.mean()))
    return pd.DataFrame(frames)


def review(root,report,code=PRIMARY):
    _,panel,_=read_data(root)
    folder=root/"neural"/code
    paths=pd.read_parquet(folder/"paths.parquet")
    policy=pd.read_parquet(folder/"policy.parquet").loc[FIRST:].filter(regex="^target_")
    policy.columns=policy.columns.str.replace("^target_","",regex=True)
    name="neural"
    report.mkdir(exist_ok=True,parents=True)
    omit(paths).to_csv(report/f"{name}_omissions.csv",index=False,float_format="%.8f")
    calls(policy,outcomes(panel.loc[code])[5]).to_csv(report/f"{name}_direction.csv",index=False,float_format="%.8f")
    recent(paths).to_csv(report/f"{name}_stages.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--code",default=PRIMARY)
    args=p.parse_args()
    review(args.root,args.report,args.code)
