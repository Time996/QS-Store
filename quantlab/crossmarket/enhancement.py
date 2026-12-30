"""Replay index member portfolios with strictly historical weights, cash, lots and minute budgets."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..brokerage import Audit
from ..intraday.sources import digest
from ..timing.execution import Assumptions
from . import DAILY, END, FIRST, REPORT, ROOT
from .book import Book, sessions
from .constituents import load, SIZE, weights_by_date
from .route import Route, TEN
from .source import Market
from .tracking import GROSS, allocate, diagnostics, history, inventory, score
from .windows import CAPACITY, Windows


@dataclass(frozen=True)
class Policy:
    name: str
    signal: str
    rule: str="risk"
    capital: int=10_000_000
    stale: bool=False
    fees: float=1.
    participation: float=.05
    hurdle: float=.002


def trials(main):
    yield main
    yield replace(main,name=main.name+"_stale",stale=True)
    yield replace(main,name=main.name+"_double",fees=2.)
    yield replace(main,name=main.name+"_thin",participation=.01)
    yield replace(main,name=main.name+"_small",capital=1_000_000)
    yield replace(main,name=main.name+"_large",capital=50_000_000)


BASE=(Policy("clone","","clone"),Policy("clone_stale","","clone",stale=True),
      Policy("simple","network","simple"),Policy("fusion","fusion"),
      Policy("low_adv","turnover_control"),Policy("frictionless_target","network",hurdle=0.),
      *trials(Policy("gated","network")))


def baseline(root):
    """Read only the saved out-of-year scores and keys. Outcome columns are never loaded."""
    frames=[]
    for year in range(int(FIRST[:4]),END.year+1):
        p=root/"models"/f"{year}.parquet"
        receipt=json.loads(p.with_suffix(".json").read_text())
        if digest(p)!=receipt["sha"] or receipt["latest_label"]>=receipt["first_test"]:
            raise ValueError("Stale or noncausal base model")
        frames.append(pd.read_parquet(p,columns=["t","sid","network","fusion","turnover_control"]))
    return pd.concat(frames,ignore_index=True)


def signal(d,k,sid):
    if k=="":
        return np.zeros(len(sid)),0
    x=d[k].reindex(sid).to_numpy(dtype=float)
    return score(x),int(np.isfinite(x).sum())


def target(policy,b,x,prior,risk):
    if policy.rule=="clone":
        return b*GROSS
    if policy.rule=="simple":
        w=b*(1.+x)
        return w*(GROSS/w.sum())
    if policy.rule!="risk":
        raise ValueError("Unknown policy")
    return allocate(b,x,prior,risk,fee=policy.hurdle)


class Check:
    """Rebuild settled shares and available cash while streaming child fills."""
    def __init__(self,book,tariff=None):
        self.costs=Audit(book.cfg,tariff,book.multiplier) if tariff is not None else None
        self.shares=book.shares.copy()
        self.cash=book.cash
        self.minimum=book.cash
        self.fills=0
        self.parents=0
        self.peak=0.
        self.error=0.

    def update(self,book,day,route):
        held=np.flatnonzero(self.shares)
        adj=self.shares[held]*day.ratio[held]
        whole=np.floor(adj)
        self.cash+=float((adj-whole)@day.prior[held])
        self.shares[held]=np.where(day.terminal[held],0,whole)
        signed={}
        last=(-1,False)
        cfg=book.cfg
        for stamp,j,minute,parent,q,value,fee in book.children:
            step=(minute,q>0)
            k=route.minutes.index(minute)
            px=route.price[j,k]
            qty=route.capacity[j,k]
            take=abs(q)
            if (stamp!=day.date or last>step or q*parent<=0 or take>qty*cfg.minute_fraction+1.e-6 or
                    abs(q*px-value)>.0001 or not (route.buys[j,k] if q>0 else route.sales[j,k])):
                raise ArithmeticError("Invalid fill")
            last=step
            prev,filled,cost,prior_min=signed.get(j,(parent,0,0.,-1))
            if (prev!=parent or minute<=prior_min or abs(filled+q)>abs(parent)
                    or abs(cost+value)>cfg.adv_fraction*day.adv[j]+1.e-5):
                raise ArithmeticError("Invalid parent or daily limit")
            signed[j]=(prev,filled+q,cost+value,minute)
            amount=abs(value)
            rate=cfg.slippage_bp+(day.tax if q<0 else 0.)+cfg.impact_bp*math.sqrt(amount/day.adv[j])
            expected=book.multiplier*(max(cfg.minimum,amount*cfg.commission_bp/10000)+amount*rate/10000)
            if abs(expected-fee)>1.e-6 or (q%day.lot[j] and q!=-self.shares[j]):
                raise ArithmeticError("Incorrect fee or lot")
            if self.costs is not None:
                self.costs.fill(value,day.adv[j],day.date,fee)
            self.cash-=fee+value
            self.shares[j]+=q
            self.peak=max(self.peak,take/qty)
            self.minimum=min(self.minimum,self.cash)
        self.fills+=len(book.children)
        self.parents+=len(signed)
        held=np.flatnonzero(self.shares)
        value=self.cash+self.shares[held]@day.mark[held]
        self.error=max(self.error,abs(book.cash-self.cash),abs(book.previous-value))
        if (len(book.trades)!=len(signed) or self.error>.001 or self.minimum<-.0001
                or not np.isfinite(value) or not np.array_equal(book.shares,self.shares)
                or (self.shares<0).any()):
            raise ArithmeticError("Unreconciled index portfolio")
        book.children.clear()
        book.trades.clear()


def replay(root,daily,capacity,report,prefix,frame,policies,*,tariff=None):
    m=Market(root)
    store=Windows(m,capacity)
    basic=daily/"stock_basic.parquet"
    if digest(basic)!=json.loads((root/"calendar.json").read_text())["daily"]["stock_basic"]:
        raise ValueError("Changed corporate action calendar")
    weights=load(root,report)
    assignments={lag:weights_by_date(m,weights,lag) for lag in (False,True)}
    times={t for code,t in assignments[False]}
    if frame.duplicated(["t","sid"]).any() or len({p.name for p in policies})!=len(policies):
        raise ValueError("Repeated policy or input")
    roster={t:x.set_index("sid") for t,x in frame[frame.t.isin(times)].groupby("t")}
    if set(roster)!=times:
        raise ValueError("Missing score date")
    all_books={}
    for code in SIZE:
        for p in policies:
            cfg=Assumptions(capital=float(p.capital),minute_fraction=p.participation,band=0.)
            book=Book(len(m.symbols),cfg,p.fees)
            all_books[code,p]=(book,Check(book,tariff))
    observations=[]
    for t,day in sessions(m,basic):
        route=Route.for_session(m,store,t,day,TEN)
        risk_cache={}
        for (code,p),(book,audit) in all_books.items():
            if audit.costs is not None:
                book.cfg=audit.costs.terms(day.date)
            goals=None
            if t in times:
                sid,b=assignments[p.stale][code,t]
                key=code,p.stale
                if key not in risk_cache:
                    risk_cache[key]=history(m,t,sid,b)
                risk=risk_cache[key]
                prior,wealth=inventory(book,day,sid)
                alpha,seen=signal(roster[t],p.signal,sid)
                w=target(p,b,alpha,prior,risk)
                goals={int(sid[i]):float(w[i]) for i in np.argsort(-w,kind="stable") if w[i]>1.e-8}
                observations.append(dict(code=code,model=p.name,date=day.date,eligible=seen,capital=p.capital,
                                         score_tilt=(w-GROSS*b)@alpha,**diagnostics(w,b,prior,risk)))
            book.step(day,goals,record=True,router=route)
            audit.update(book,day,route)
        if t in times and day.date.month in (1,7):
            print(day.date.date(),"portfolios",len(all_books),flush=True)
    curves,checks=[],[]
    for (code,p),(book,audit) in all_books.items():
        curves.append(book.result().reset_index().assign(code=code,model=p.name,capital=p.capital))
        checks.append(dict(code=code,model=p.name,parents_executed=audit.parents,children=audit.fills,
                           peak=audit.peak,minimum_cash=audit.minimum,balance_error=audit.error,
                           **(audit.costs.totals() if audit.costs is not None else {})))
    output=pd.concat(curves,ignore_index=True)
    output.to_parquet(root/f"{prefix}_paths.parquet",index=False,compression="zstd")
    diagnostics_frame=pd.DataFrame(observations)
    diagnostics_frame.to_parquet(root/f"{prefix}_targets.parquet",index=False,compression="zstd")
    pd.DataFrame(checks).to_csv(report/f"{prefix}_audit.csv",index=False,float_format="%.10f")
    keys=["code","model"]
    summary=diagnostics_frame.groupby(keys).agg(names=("target_names","mean"),eligible=("eligible","mean"),
        mean_te=("estimated_te","mean"),max_te=("estimated_te","max"),active=("target_active","mean"),
        max_deviation=("max_deviation","max"),tilt=("score_tilt","mean"),change=("requested_change","mean"))
    summary.to_csv(report/f"{prefix}_targets.csv",float_format="%.9f")
    print("verified child fills",sum(s["children"] for s in checks),flush=True)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--daily",type=Path,default=DAILY)
    p.add_argument("--capacity",type=Path,default=CAPACITY)
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    replay(a.root,a.daily,a.capacity,a.report,"enhance",baseline(a.root),BASE)
