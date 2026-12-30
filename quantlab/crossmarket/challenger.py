"""Common diagnostics for out-of-year forecasts. Scores never change the clock or universe."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .accounts import Accounts
from .attribution import liquidity
from .book import sessions
from .capacity import Experiment, annual_results, execute, save, standard, tabulate
from .names import FOCUS, matched
from .portfolio import pairing
from .predictive import aggregate, evaluate
from .risk_portfolio import RiskPolicy, inputs
from .signals import clocks
from .windows import Windows


def align(scores,extra,methods):
    keys=["t","sid"]
    if (not methods or len(set(methods))!=len(methods) or set(methods).intersection(scores.columns)
            or extra.duplicated(keys).any() or not extra[keys].equals(scores[keys])):
        raise ValueError("Ambiguous or mismatched forecast schedule")
    values=extra[list(methods)].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (abs(values)>1.).any():
        raise ValueError("Scores must be centered percentiles")
    scores[list(methods)]=values
    return scores


def inventory(frame,n,methods):
    q=frame[list(methods)].to_numpy(dtype=float).T
    ids=frame.sid.to_numpy(dtype=int)
    if (len(np.unique(ids))!=len(ids) or not ((ids>=0)&(ids<n)).all() or
            not np.isfinite(q).all() or (abs(q)>1.).any()):
        raise ValueError("Invalid weekly panel")
    goals=np.zeros((1+len(methods),n))
    goals[0,ids]=.5
    goals[1:,ids]=np.where(q>=.6,.9,np.where(q<=-.6,.1,.5))
    return goals


def accounts(m,basic,store,scores,methods):
    plan=clocks(m.dates)
    panel=scores.loc[scores.t.isin(plan.loc[plan.week,"t"]),["sid","t",*methods]]
    weeks={t:g for t,g in panel.groupby("t",sort=True)}
    count=len(m.symbols)
    bank=Accounts(count,strategies=len(methods)+1)
    for t,day in sessions(m,basic):
        goal=inventory(weeks[t],count,methods) if t in weeks else None
        bank.step(day,goal,volume=store.volume(t))
    return bank.summary(m.symbols,methods=("half",*methods))


def guard(locked,rerun):
    fields=["days","sharpe","net","drawdown","exposure","buys","sells"]
    def keyed(f):
        return f.set_index(["symbol","method"]).loc[:,fields].sort_index()
    a,b=keyed(locked),keyed(rerun)
    a=a.loc[a.index.get_level_values(1).isin(b.index.get_level_values(1))]
    b=b.loc[b.index.get_level_values(1).isin(a.index.get_level_values(1))]
    if not len(b) or not a.index.equals(b.index) or not np.allclose(a,b,atol=1.e-9,rtol=0.,equal_nan=True):
        raise ValueError("Matched single-stock controls differ from the original replay")


def compare(root,daily,capacity,report,prefix,extra,methods,pairs,stresses=()):
    m,scores,_=inputs(root,daily)
    align(scores,extra,methods)
    report.mkdir(exist_ok=True,parents=True)
    def write(key,table):
        table.to_csv(report/(prefix+"_"+key+".csv"),index=False,float_format="%.9f")
    controls=tuple(sorted({k for pair in pairs for k in pair}-set(methods)))
    models=(*controls,*methods)
    panel=pd.concat([evaluate(m,scores,h,models) for h in (5,20)],ignore_index=True)
    stats,diffs=aggregate(panel,pairs)
    write("signals",stats)
    write("effects",diffs)
    group=panel.groupby(["model","horizon",panel.date.dt.year])
    write("years",group.agg(ic=("ic","mean"),high=("high","mean"),size_adj=("size_adj","mean")).reset_index())
    print(stats.query("horizon==20")[["model","ic","high","size_adj","years_positive","recent"]]
          .round(5).to_string(index=False),flush=True)
    basic=daily/"stock_basic.parquet"
    store=Windows(m,capacity)
    specs=[Experiment("window",RiskPolicy(k,k),record=True) for k in methods]
    for key in stresses:
        if key not in methods:
            raise ValueError("Unknown stress model")
        policy=RiskPolicy(key,key)
        specs.extend([Experiment("window",policy,size) for size in (1_000_000,50_000_000)])
        specs.extend([Experiment("double",policy,fees=2.),Experiment("one_percent",policy,participation=.01)])
    curves,orders,fills=execute(m,scores,basic,store,specs)
    save(root,prefix,curves,orders,fills)
    baseline=standard(pd.read_parquet(root/"capacity_paths.parquet"))
    baseline=baseline[baseline.model.isin(controls)]
    all_paths=pd.concat([baseline,curves],ignore_index=True)
    result=tabulate(all_paths)
    base=standard(all_paths)
    write("portfolio",result)
    write("annual",annual_results(base))
    write("pairs",pairing(base,pairs))
    write("liquidity",liquidity(m,orders,scores))
    print(standard(result)[["model","annual","sharpe","drawdown","buy_ratio","recent","without_2024"]]
          .round(4).to_string(index=False),flush=True)
    del orders,fills
    account_models=tuple(dict.fromkeys(("fusion","network",*methods)))
    table=accounts(m,basic,store,scores,account_models)
    guard(pd.read_parquet(root/"stock_volume_accounts.parquet"),table)
    table.to_parquet(root/f"{prefix}_accounts.parquet",index=False)
    write("core",table[table.symbol.isin(FOCUS)])
    summary=pd.concat([matched(table,n) for n in (1,252,756,1260)],ignore_index=True)
    write("stocks",summary)
    print(summary.query("minimum==756")[["method","names","median_sharpe","improve","meets"]]
          .round(4).to_string(index=False),flush=True)
