"""Does avoiding high-turnover winners help an executable long-only portfolio?"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import DAILY, REPORT, ROOT
from .capacity import Experiment, annual_results, execute, save, standard, tabulate
from .portfolio import pairing
from .ranks import sections
from .reversals import activity, ordered, returns
from .risk_portfolio import RiskPolicy, inputs, select
from .signals import clocks
from .windows import CAPACITY, Windows

CONTROLS=("equal","turnover_control","network","fusion")
SCREENS=("joint","active","strong")


def flags(churn, gain):
    """Use the same within-active sorting as the weekly spread, including ties."""
    active=churn>=.8
    joint=np.zeros(len(churn),bool)
    joint[active]=ordered(gain[active])>=.8
    return dict(joint=joint,active=active,strong=ordered(gain)>=.8)


def monthly(m,scores):
    plan=clocks(m.dates)
    data=scores[scores.t.isin(plan.loc[plan.month,"t"])].copy()
    out={key:np.zeros(len(data),bool) for key in SCREENS}
    for sl in sections(data.t.to_numpy()):
        f=data.iloc[sl]
        t,j=int(f.t.iloc[0]),f.sid.to_numpy(dtype=int)
        marked=flags(activity(m,t,j),returns(m,t,j)["short5"])
        for key,x in marked.items():
            out[key][sl]=x
    for key,x in out.items():
        data[key]=x
    return data


def choose(f, policy, held, symbols, records):
    block=policy.key.removeprefix(policy.signal+"_")
    if block not in SCREENS:
        raise ValueError("Unknown exclusion")
    before=select(f,policy,held,symbols)
    subset=f[~f[block]]
    after=select(subset,policy,held,symbols)
    excluded=set(f.loc[f[block],"sid"])
    records.append(dict(model=policy.key,t=int(f.t.iloc[0]),eligible=len(f),blocked=len(excluded),
                        direct=len(excluded.intersection(before)),replaced=len(set(before)-set(after)),
                        held_before=sum(held[j]>0 for j in excluded)))
    return after


def study(root,daily,capacity,report):
    m,scores,_=inputs(root,daily)
    data=monthly(m,scores)
    del scores
    specs=[Experiment("window",RiskPolicy(name+"_"+screen,name),record=True)
           for name in CONTROLS for screen in SCREENS]
    records=[]
    def selector(*args):
        return choose(*args,records)
    curves,orders,fills=execute(m,data,daily/"stock_basic.parquet",Windows(m,capacity),specs,selector)
    save(root,"screen",curves,orders,fills)
    controls=standard(pd.read_parquet(root/"capacity_paths.parquet"))
    controls=controls[controls.model.isin(CONTROLS)]
    all_paths=pd.concat([controls,curves],ignore_index=True)
    pairs=[(s.policy.key,s.policy.signal) for s in specs]
    comparison=pairing(all_paths,pairs)
    obs=pd.DataFrame(records)
    if obs.duplicated(["model","t"]).any() or len(obs)!=data.t.nunique()*len(specs):
        raise ValueError("Incomplete decision schedule")
    affected=obs.groupby("model").agg(months=("t","size"),eligible=("eligible","sum"),
        excluded=("blocked","sum"),direct=("direct","sum"),replaced=("replaced","sum"),
        incumbents=("held_before","sum"),months_hit=("direct",lambda s:(s>0).sum())).reset_index()
    summary=tabulate(all_paths)
    report.mkdir(exist_ok=True,parents=True)
    for name,x in (("results",summary),("pairs",comparison),("changes",affected),
                   ("annual",annual_results(all_paths))):
        x.to_csv(report/f"screen_{name}.csv",index=False,float_format="%.9f")
    print(summary[["model","annual","sharpe","drawdown","turnover","recent"]].round(4).to_string(index=False))
    print(affected.loc[affected.model.str.endswith("_joint")].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--daily",type=Path,default=DAILY)
    p.add_argument("--capacity",type=Path,default=CAPACITY)
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    study(a.root,a.daily,a.capacity,a.report)
