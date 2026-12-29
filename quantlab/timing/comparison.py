"""Common exposure controls, paired tests and replay scenarios for new 10:00 research."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import sharpe
from . import FIRST, PRIMARY
from .deep_policy import SEEDS
from .dual_clock import DualBook
from .dual_review import match, statistics
from .evaluate import drawdown
from .execution import tradable
from .risk_budget import threshold_signal
from .train import spec, YEARS

SCENARIOS = (("ten",10,6,1.), ("double",10,6,2.), ("delay",10,16,1.), ("one",1,6,1.))


def reference(root, meta, dates):
    folder = root/"neural"/PRIMARY
    if json.loads((folder/"training.json").read_text(encoding="utf8")) != spec(meta,PRIMARY):
        raise ValueError("Incompatible reference model")
    weights = []
    for seed in SEEDS:
        f = pd.concat([pd.read_parquet(folder/f"{year}_robust_{seed}.parquet") for year in YEARS])
        if not (dates.equals(f.index) and (f.label_exit.dt.year < f.index.year).all()):
            raise ValueError("Reference training calendar mismatch")
        weights.append(f.weight.astype(float))
    return sum(weights) / len(weights)


def policies(votes, d):
    if (not votes.index.equals(d.index[d.index.year>=min(YEARS)]) or not votes.columns.is_unique
            or not ((votes>=0)&(votes<=1)).all().all()):
        raise ValueError("Invalid weights or missing lookback calendar")
    states = {}
    ok = tradable(d).reindex(votes.index)
    for name,w in votes.items():
        if name.endswith("_trim"):
            raise ValueError("Reserved suffix")
        raw = w.ewm(span=5,adjust=False).mean().where(ok)
        states[name] = raw
        states[name+"_trim"] = threshold_signal(raw)
    return pd.DataFrame(states)


def paired(returns, pairs, ix):
    """Simultaneous intervals based on the maximum centered absolute Sharpe difference."""
    if not pairs or not returns.index.is_unique or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Need paired finite paths")
    names = sorted({x for pair in pairs for x in pair})
    daily = {name:returns[name].to_numpy() for name in names}
    center = {name:float(sharpe(a)) for name,a in daily.items()}
    boot = {name:sharpe(a[ix]) for name,a in daily.items()}
    shifts = np.array([center[a]-center[b] for a,b in pairs])
    comparisons = np.array([boot[a]-boot[b] for a,b in pairs])
    if not np.isfinite(comparisons).all() or not np.isfinite(shifts).all():
        raise ValueError("Zero-variance path cannot support Sharpe inference")
    extreme = np.abs(comparisons-shifts[:,None]).max(axis=0)
    width = np.quantile(extreme,.95)
    lo,hi = np.quantile(comparisons,[.025,.975],axis=1)
    return pd.DataFrame([dict(model=a,control=b,delta=x,lo=l,hi=h,sim_lo=x-width,sim_hi=x+width,
                              p_adjusted=(1+(extreme>=abs(x)).sum())/(1+len(ix)))
                         for (a,b),x,l,h in zip(pairs,shifts,lo,hi,strict=True)])


def annual(path):
    for year,g in path.groupby(path.index.year):
        yield dict(year=year,days=len(g),sharpe=float(sharpe(g.ret)),net=(1+g.ret).prod()-1,
                   drawdown=drawdown(g.ret),exposure=g.exposure.mean(),fees=g.fee.sum())


def replay(d, grid, targets, pairs, root, report, prefix, scenarios=SCENARIOS, *, responses=None):
    report.mkdir(exist_ok=True,parents=True)
    if responses is None:
        responses = {}
    if set(responses).difference(targets.columns):
        raise ValueError("A response has no matching policy")
    dates = d.loc[FIRST:].index
    ix = stationary(len(dates),20,1999)
    records, paths, calendar = [], [], []
    for scenario,minutes,delay,cost in scenarios:
        book = DualBook(PRIMARY,d,grid,FIRST,minutes=minutes,delay=delay)
        for name,w in targets.items():
            path = book.run(w,np.nan,cost,response=responses.get(name))
            control = match(book,path,(w,np.nan),cost)
            row = statistics(path,control,ix if scenario=="ten" else None)
            records.append(dict(model=name,scenario=scenario,**row,
                                recent=float(sharpe(path.ret[path.index.year>=2025])),
                                excluding_2024=float(sharpe(path.ret[path.index.year!=2024]))))
            if scenario=="ten":
                paths.append(path.assign(model=name,matched_ret=control.ret))
                calendar.extend(dict(model=name,**a) for a in annual(path))
        print(prefix,scenario,flush=True)
    paths = pd.concat(paths)
    scores = pd.DataFrame(records)
    intervals = paired(paths.pivot(columns="model",values="ret"),pairs,ix)
    for name,data in [("scores",scores),("paired",intervals),("annual",pd.DataFrame(calendar))]:
        data.to_csv(report/f"{prefix}_{name}.csv",index=False,float_format="%.8f")
    paths.to_parquet(root/f"{prefix}_paths.parquet")
    targets.to_parquet(root/f"{prefix}_weights.parquet")
    print(scores.query("scenario=='ten'")[["model","sharpe","drawdown","recent","excluding_2024"]].to_string(index=False))
    return scores, intervals
