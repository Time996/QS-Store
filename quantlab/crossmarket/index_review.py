"""Matched CSI total-return and public-fund comparisons. Keep mandate differences visible."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import sharpe
from ..timing.evaluate import drawdown
from . import ROOT, REPORT
from .index_data import ETFS, FUNDS, PRICE, load

PRIMARY = ("fusion","network")
DETAIL = (*PRIMARY,"network_300","fusion_300","turnover_control","risk","liquid","stable")


def metrics(r,b):
    if (not r.index.equals(b.index) or not r.index.is_unique or not r.index.is_monotonic_increasing or len(r)<2
            or not (np.isfinite(r)&np.isfinite(b)&(r>-1.)&(b>-1.)).all()):
        raise ValueError("Both series must use the same ordered observation clock")
    n=len(r)
    annual = np.expm1(np.log1p(r).mean()*252)
    bench = np.expm1(np.log1p(b).mean()*252)
    er = r-b
    te = er.std()*np.sqrt(252)
    ratio = (1+r)/(1+b)-1.
    log = np.log1p(ratio)
    rolling = np.expm1(log.rolling(252).sum().dropna().to_numpy())
    annual_log = log.groupby(log.index.year).sum()
    return dict(first=r.index[0],last=r.index[-1],days=n,net=(1+r).prod()-1.,annual=annual,
                volatility=r.std()*np.sqrt(252),sharpe=float(sharpe(r)),drawdown=drawdown(r),
                benchmark_annual=bench,annual_difference=annual-bench,
                annual_relative=np.expm1(log.mean()*252),active_arithmetic=er.mean()*252,
                tracking_error=te,information=er.mean()*252/te if te>1.e-12 else np.nan,
                beta=r.cov(b)/b.var() if b.var()>1.e-14 else np.nan,relative_drawdown=drawdown(ratio),
                rolling_win=(rolling>0.).mean() if len(rolling) else np.nan,
                worst_rolling=rolling.min() if len(rolling) else np.nan,
                years_ahead=int((annual_log>0.).sum()),years=len(annual_log))


def paired(pairs, trials=2999):
    """Stationary blocks shared across all comparisons. Family contains all model-peer pairs."""
    if not pairs:
        raise ValueError("No comparison")
    index = pairs[0][2].index
    ix = stationary(len(index),20,repetitions=trials)
    metadata, centers, samples = [], [], []
    for k,j,r,b in pairs:
        if not index.equals(r.index):
            raise ValueError("No common inference interval")
        stats = metrics(r,b)
        log = np.log1p(r.to_numpy())-np.log1p(b.to_numpy())
        centers.append(log.mean()*252)
        samples.append(log[ix].mean(axis=1)*252)
        metadata.append(dict(model=k,control=j,**stats))
    x = np.asarray(centers)
    est = np.array(samples).T
    error = est-x[None,:]
    sd = error.std(axis=0,ddof=1)
    if not np.all(sd > 1.e-10):
        raise ValueError("Degenerate comparison")
    worst = np.max(np.abs(error/sd),axis=1)
    width = np.quantile(worst,.95)*sd
    result = pd.DataFrame(metadata)
    result["lo"], result["hi"] = np.expm1(np.quantile(est,[.025,.975],axis=0))
    result["sim_lo"] = np.expm1(x-width)
    result["sim_hi"] = np.expm1(x+width)
    result["adjusted_p"] = [(1+(worst>=abs(v)).sum())/(trials+1) for v in x/sd]
    return result


def paths(root):
    from .capacity import standard
    f = pd.read_parquet(root/"capacity_paths.parquet")
    return standard(f).pivot(index="date",columns="model",values="ret")


def summarize_one(model,x,index,b,kind):
    full = dict(model=model,benchmark=index,kind=kind)
    rows = [dict(**full,sample="all",**metrics(x,b))]
    recent = x.index.year>=2025
    rows.append(dict(**full,sample="recent",**metrics(x[recent],b[recent])))
    for year,r in x.groupby(x.index.year):
        rows.append(dict(**full,sample=str(year),**metrics(r,b.loc[r.index])))
    return rows


def run(root,report):
    ref=load(root)
    pnl=paths(root)
    records,pairs=[],[]
    for index,funds in FUNDS.items():
        b=ref[index]
        for name,kind in [(index,"total_return"), (PRICE[index],"price"), (ETFS[index],"etf"),
                          *((code,"public_enhanced") for code in funds)]:
            records.extend(summarize_one(name,ref[name],index,b,kind))
        for model in DETAIL:
            r=pnl[model]
            records.extend(summarize_one(model,r,index,b,"active_simulation"))
            if model in PRIMARY:
                for control in [index,*funds]:
                    pairs.append((model,control,r,ref[control]))
    stats=pd.DataFrame(records)
    report.mkdir(exist_ok=True,parents=True)
    stats.to_csv(report/"reference_results.csv",index=False,float_format="%.9f")
    differences=paired(pairs)
    differences.to_csv(report/"reference_pairs.csv",index=False,float_format="%.9f")
    print(stats.query("sample=='all'")[["benchmark","model","annual","sharpe","annual_relative",
          "tracking_error","information","beta","relative_drawdown","rolling_win"]].round(4).to_string(index=False))
    print("paired",len(differences),"positive simultaneous",int((differences.sim_lo>0).sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    run(a.root,a.report)
